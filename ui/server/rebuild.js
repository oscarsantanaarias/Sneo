import { checkRebuilt, checkSame, checkTexts, checkVirtual, readableNumbers } from './rebuildCheck.js';
import { existsSync } from 'node:fs';
import { readdir } from 'node:fs/promises';
import path from 'node:path';
import { readJson, updateJson } from './storage.js';

// el mapa de una reconstruccion: cada funcion sale una sola vez y sus llamadas van por nombre, en el orden del original
// el orden lo decide este archivo y no el modelo: solo hay una funcion activa y nadie puede saltarsela
// estados: pending, active, written, verified, blocked, library

// con guion bajo delante para no confundir una funcion del programa como guard_tower
const systemName = /^(__imp_|_+(scrt_|security_|guard_|crt|acrt|vcrt|except|cxxframe|rtc_|chkstk|alloca)|std::|operator (new|delete))/i;

const emptyMap = () => ({roots: [], skip: [], active: '', functions: {}, vtables: {}});

const isLibrary = (map, call) => Boolean(call.library) || systemName.test(call.name)
  || map.skip.some(word => call.name.toLowerCase().startsWith(word.toLowerCase()));

const addFunction = (map, call) => {
  if(!call?.name) throw new Error('A function needs a name.');
  if(Object.hasOwn(map.functions, call.name)) return call.name;
  // si se renombro en ida sigue siendo la misma, la direccion no cambia
  const same = call.address && Object.keys(map.functions).find(name => map.functions[name].address === call.address);
  if(same) return same;
  map.functions[call.name] = {state: isLibrary(map, call) ? 'library' : 'pending', address: call.address || '', calls: [], file: '', why: ''};
  return call.name;
};

const getFunction = (map, name) => {
  if(!Object.hasOwn(map.functions, name)) throw new Error(`${name} is not in the map.`);
  return map.functions[name];
};

// la primera sin escribir bajando desde las raices; el camino dice por donde se llego
// las apartadas no paran el recorrido, salen cuando ya no queda otra
const findNext = (map) => {
  let aside = null;
  const seen = new Set();
  const stack = [...map.roots].reverse().map(name => ({name, path: [name]}));

  while(stack.length){
    const {name, path} = stack.pop();
    if(seen.has(name)) continue;
    seen.add(name);

    const item = getFunction(map, name);
    if(item.state === 'library') continue;
    if(['pending', 'active'].includes(item.state)) return {name, path, ...item};
    if(item.state === 'blocked') aside = aside || {name, path, ...item};

    for(const call of [...item.calls].reverse()){
      if(!seen.has(call)) stack.push({name: call, path: [...path, call]});
    }
  }

  return aside;
};

const reaches = (map, from, target) => {
  const seen = new Set();
  const stack = [from];

  while(stack.length){
    const name = stack.pop();
    if(name === target) return true;
    if(seen.has(name)) continue;
    seen.add(name);
    stack.push(...getFunction(map, name).calls);
  }

  return false;
};

const change = (file, edit) => updateJson(file, emptyMap(), edit);

const needActive = (map, name) => {
  if(map.active !== name) throw new Error(map.active ? `Finish ${map.active} first (exact spelling: "${map.active}", you passed "${name}").` : `${name} is not active, ask for the next function.`);
  return getFunction(map, name);
};

export const rebuildRead = (file) => readJson(file, emptyMap());

// roots puede crecer despues con callbacks, hilos y tablas virtuales; skip son prefijos de librerias que pone el usuario
export const rebuildStart = (file, roots, skip = [], bits = 32) => change(file, (map) => {
  map.bits = bits;
  map.skip = [...new Set([...map.skip, ...skip.filter(Boolean)])];

  for(const root of roots){
    const name = addFunction(map, root);
    if(!map.roots.includes(name)) map.roots.push(name);
  }
});

// siempre devuelve la misma hasta que se escriba, aunque se cierre el programa en medio
export const rebuildNext = (file, sources = []) => change(file, (map) => {
  const next = findNext(map);
  if(!next || next.state === 'blocked') return next;
  // los archivos que ya estaban sueltos antes de esta funcion
  if(map.active !== next.name || !map.loose){
    const known = new Set(Object.values(map.functions).map(item => item.file));
    map.loose = sources.filter(source => !known.has(source));
    map.reads = [];
  }
  map.functions[next.name].state = 'active';
  map.active = next.name;
  return {...next, state: 'active'};
});

const saveCalls = (map, item, {calls = [], indirect = [], vtables = []}) => {
  // lo que esta en una tabla virtual se alcanza desde quien pone la tabla
  const reached = [...calls, ...vtables.flatMap(table => table.slots)];
  item.calls = [...new Set(reached.map(call => addFunction(map, call)))];
  if(indirect.length) item.indirect = indirect.map(({at, slot}) => ({at, slot}));
  for(const table of vtables) map.vtables[table.address] = {class: table.class, slots: table.slots.map(slot => addFunction(map, slot))};
};

// calls sale de ida o ghidra, no de lo que diga el modelo
export const rebuildWritten = (file, name, {file: source = '', symbol = '', ...original} = {}) => change(file, (map) => {
  const item = needActive(map, name);
  if(!source) throw new Error(`${name} has no source file.`);
  saveCalls(map, item, original);
  delete item.tries;
  item.why = '';
  item.file = source;
  item.symbol = symbol;
  item.state = 'written';
  map.active = '';
});

const needWritten = (map, name) => {
  const item = getFunction(map, name);
  if(!['written', 'verified'].includes(item.state)) throw new Error(`${name} is ${item.state}, only a written function can be moved.`);
  return item;
};

// cuando se entiende mejor el programa una funcion puede cambiar de nombre, de clase o de carpeta
export const rebuildMoved = (file, name, {file: source, symbol = ''}) => change(file, (map) => {
  const item = needWritten(map, name);
  item.file = source;
  item.symbol = symbol || item.symbol;
});

// se verifica subiendo: antes tienen que estarlo las que llama, menos las que se llaman entre si
export const rebuildVerified = (file, name) => change(file, (map) => {
  const item = getFunction(map, name);
  if(item.state !== 'written') throw new Error(`${name} is ${item.state}, only a written function can be verified.`);
  const missing = item.calls.filter(call => !['verified', 'library'].includes(getFunction(map, call).state)
    && !(getFunction(map, call).state === 'written' && reaches(map, call, name)));
  if(missing.length) throw new Error(`Verify first what ${name} calls: ${missing.join(', ')}.`);
  item.state = 'verified';
});

// atascada: se aparta con su motivo para que la vea el usuario y el recorrido sigue por las que llama
export const rebuildBlocked = (file, name, why, original = {}) => change(file, (map) => {
  const item = needActive(map, name);
  if(!why) throw new Error('Say why it is blocked.');
  saveCalls(map, item, original);
  item.state = 'blocked';
  item.why = why;
  map.active = '';
});

// tres veces el mismo rechazo o diez en total es que asi no va a pasar
const sameTries = 3, allTries = 10;
const rebuildRefused = (file, name, why, {file: source = '', symbol = ''}) => change(file, (map) => {
  const item = needActive(map, name);
  const before = item.tries || {same: 0, all: 0, why: ''};
  item.tries = {same: before.why === why ? before.same + 1 : 1, all: before.all + 1, why};
  item.file = source;
  item.symbol = symbol;
  return item.tries.same >= sameTries || item.tries.all >= allTries;
});

export const rebuildUnblock = (file, name, {library = false} = {}) => change(file, (map) => {
  const item = getFunction(map, name);
  if(item.state !== 'blocked') throw new Error(`${name} is not blocked.`);
  item.state = library ? 'library' : 'pending';
  item.why = '';
  delete item.tries;
});

export const rebuildProgress = (map) => {
  const count = {pending: 0, active: 0, written: 0, verified: 0, blocked: 0, library: 0};
  for(const item of Object.values(map.functions)) count[item.state]++;
  const aside = Object.entries(map.functions).filter(([, item]) => item.state === 'blocked').map(([name, item]) => ({name, file: item.file, why: item.why.slice(0, 200)}));
  return {...count, total: Object.keys(map.functions).length - count.library, next: findNext(map), ...(aside.length ? {setAside: aside.slice(0, 20)} : {})};
};

// una casilla dice que posiciones pueden ser, no cual es: hay que probarlo con la clase del objeto
const withCandidates = (map, indirect) => indirect.map(call => ({
  ...call,
  candidates: call.slot === undefined ? [] : Object.values(map.vtables).filter(table => table.slots[call.slot])
    .map(table => ({class: table.class, name: table.slots[call.slot]})).slice(0, 20)
}));

// el mapa y los originales solo los escribe re_rebuild, si no el modelo podria inventarse el avance
export const checkMapFiles = (args) => {
  const files = [args.file, args.target, args.from, args.to, ...(Array.isArray(args.changes) ? args.changes : []).map(change => change?.file)];
  const own = files.some(file => /^(\.?\/)*(rebuild\.json$|original(\/|$))/i.test(String(file || '').trim().replace(/\\/g, '/')));
  if(own) throw new Error('rebuild.json and original/ are written only by re_rebuild. If re_rebuild fails, stop and tell the user what it said.');
};

export const sourceFiles = async (folder) => (await readdir(folder, {recursive: true}).catch(() => []))
  .map(file => file.replace(/\\/g, '/')).filter(file => /\.(c|cc|cpp|cxx)$/i.test(file) && !/^(original|node_modules|\.git)\//.test(file));

const inside = (folder, file) => path.relative(folder, path.resolve(folder, String(file || '').trim())).replace(/\\/g, '/');
const addressOf = (text) => /^(?:sub_|0x)?0*([0-9a-f]+)h?$/i.exec(String(text || '').trim())?.[1].toLowerCase() || '';
const otherReads = 2;

// una funcion cada vez: con una a medias no se abren mas archivos ni se decompila media aplicacion
// devuelve por que no se puede, o nada
export const rebuildRefusal = async (folder, tool, args = {}, message = '') => {
  if(!['write_file', 'propose_patch', 'ida', 're_map'].includes(tool)) return '';
  const file = path.join(folder, 'rebuild.json');
  if(!existsSync(file)) return '';
  const map = await rebuildRead(file);
  const next = findNext(map);
  if(!next || next.state === 'blocked') return '';
  const turn = map.active ? `${map.active} is not finished` : `the next function is ${next.name}`;
  const step = map.active ? `Write it and call re_rebuild written with name ${map.active}.` : 'Call re_rebuild next.';

  if(['write_file', 'propose_patch'].includes(tool)){
    const names = [args.file, ...(Array.isArray(args.changes) ? args.changes : []).map(item => item?.file)].filter(Boolean).map(name => inside(folder, name));
    const fresh = names.filter(name => !name.startsWith('..') && /\.(c|cc|cpp|cxx)$/i.test(name) && !existsSync(path.join(folder, name)) && !String(message).includes(path.basename(name)));
    if(!fresh.length) return '';
    if(!map.active) return `${fresh[0]} was not created: ${turn}. ${step}`;
    const known = new Set([...(map.loose || []), ...Object.values(map.functions).map(item => item.file && inside(folder, item.file))]);
    const open = map.loose ? (await sourceFiles(folder)).filter(name => !known.has(name)) : [];
    return open.length || fresh.length > 1 ? `${fresh[0]} was not created: ${turn}${open.length ? ` and ${open[0]} is not accepted yet` : ''}. One function at a time. ${step}` : '';
  }

  if(tool === 're_map') return `re_map decompiles many functions at once and ${turn}. One function at a time. ${step}`;
  if(tool !== 'ida') return '';
  const [, target] = /^\s*(?:DECOMPILE|DECOMP|DECOMP_XREF|DISASM|FUNCTION|FUNC|TRACE|PCODE)\s+(\S+)/i.exec(String(args.command || '')) || [];
  const address = addressOf(target);
  if(!address || String(message).toLowerCase().includes(address)) return '';
  if(!map.active) return `Not decompiled: ${turn}. ${step} It already brings the pseudo-C, the calls and their types.`;
  if(address === addressOf(map.functions[map.active].address)) return '';
  const reads = map.reads || [];
  if(reads.includes(address)) return '';
  if(reads.length >= otherReads) return `Not decompiled: ${turn} and you already read ${otherReads} other functions for it. ${step} The functions it calls come later, each in its turn: declare them now with a real name.`;
  await change(file, (saved) => { saved.reads = [...(saved.reads || []), address]; });
  return '';
};

// lo que falta, para que el agente siga solo hasta acabar
export const rebuildLeft = async (folder) => {
  const file = path.join(folder, 'rebuild.json');
  if(!existsSync(file)) return null;
  const {written, verified, blocked, next, total} = rebuildProgress(await rebuildRead(file));
  if(!next || next.state === 'blocked') return null;
  return {name: next.name, active: next.state === 'active', done: written + verified + blocked, total};
};

const actions = ['start', 'next', 'written', 'moved', 'verified', 'blocked', 'unblock', 'progress'];

// ask pregunta a ida y devuelve el json; readSource lee un archivo del proyecto , saveOriginal guarda el pseudo c para comparar y compile da los errores del compilador
export const runRebuild = async (file, args, {ask, readSource, readSources, saveOriginal, compile}) => {
  const {action, name} = args;
  if(!actions.includes(action)) throw new Error(`action must be one of: ${actions.join(', ')}.`);

  if(action === 'start'){
    const program = await ask('START');
    if(program.bits !== 32 && program.bits !== 64) throw new Error('Only 32-bit and 64-bit programs are supported.');
    const signatures = await ask('LIBS');
    const roots = args.address ? [await ask(`FUNCTION ${args.address}`)] : program.main;
    if(!roots.length) throw new Error('IDA does not know where main is. Ask the user for its address and pass it in address.');
    await rebuildStart(file, roots.map(({name: root, address}) => ({name: root, address})), args.skip || [], program.bits);
    return {program: program.file, bits: program.bits, guessedMain: !args.address && program.guessed, libraryFunctions: signatures.library, functions: signatures.functions, ...rebuildProgress(await rebuildRead(file))};
  }

  if(action === 'next'){
    const next = await rebuildNext(file, await sourceFiles(path.dirname(file)));
    if(!next) return {done: true, ...rebuildProgress(await rebuildRead(file))};
    if(next.state === 'blocked') return {...next, note: 'Only the ones set aside are left. Tell the user which they are and why, and stop.'};
    const {asm, ok, ...original} = await ask(`FUNCTION ${next.address}`);
    const originalFile = await saveOriginal(next.name, next.address, readableNumbers(original.code) || asm.join('\n'));
    const map = await rebuildRead(file);
    // lo ya escrito que tiene que ver con esta: a quien llama y quien la llama
    const near = new Set([...next.path, ...[...original.calls, ...original.taken].map(call => call.name)]);
    const rebuilt = Object.entries(map.functions).filter(([known, item]) => item.file && near.has(known))
      .map(([known, item]) => ({name: known, symbol: item.symbol || known, file: item.file}));
    const classes = Object.values(map.vtables).filter(table => table.class).map(table => ({class: table.class, methods: table.slots}));
    // sin hex-rays solo queda el listado para entenderla
    return {...next, originalFile, rebuilt, classes, original: {...original, ...(original.code ? {code: readableNumbers(original.code)} : {asm}), indirect: withCandidates(map, original.indirect)}};
  }

  if(action === 'written' || action === 'moved'){
    const map = await rebuildRead(file);
    const {address} = action === 'written' ? needActive(map, name) : getFunction(map, name);
    if(action === 'moved') needWritten(map, name);
    const original = await ask(`FUNCTION ${address}`);
    const found = {...original, calls: [...original.calls, ...original.taken]};
    try{
      checkRebuilt(await readSource(args.file), args.symbol || getFunction(map, name).symbol || name, original);
      const sources = await readSources();
      checkTexts(sources, name, original);
      // aqui solo su archivo y los .h: el mismo numero en otro archivo no demuestra nada
      checkSame(`${await readSources(true)}\n${await readSource(args.file)}`, name, original, map);
      const inTable = Object.values(map.vtables).some(table => table.class && table.slots.includes(name));
      if(inTable) checkVirtual(sources, args.symbol || getFunction(map, name).symbol || name);
      const errors = await compile(args.file, map.bits || 32);
      if(errors) throw new Error(`${args.file} does not compile, fix it and call written again:\n${errors}`);
    }catch(error){
      const why = String(error.message || error);
      if(action === 'moved' || !await rebuildRefused(file, name, why, args)) throw error;
      await rebuildBlocked(file, name, why, found);
      return {accepted: false, note: `${name} was refused too many times, so it is set aside for the user with its reason. Leave its file as it is and call next now.`, ...rebuildProgress(await rebuildRead(file))};
    }
    if(action === 'moved') await rebuildMoved(file, name, args);
    else await rebuildWritten(file, name, {...found, file: args.file, symbol: args.symbol || ''});
  }

  if(action === 'verified') await rebuildVerified(file, name);
  if(action === 'blocked'){
    const item = needActive(await rebuildRead(file), name);
    if(!item.tries) throw new Error(`${name} was never sent. Write it first and call written: if it cannot pass it is set aside by itself.`);
    const original = await ask(`FUNCTION ${item.address}`);
    await rebuildBlocked(file, name, args.why, {...original, calls: [...original.calls, ...original.taken]});
  }
  if(action === 'unblock') await rebuildUnblock(file, name, {library: Boolean(args.library)});
  return rebuildProgress(await rebuildRead(file));
};
