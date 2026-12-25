import { checkRebuilt } from './rebuildCheck.js';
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
const findNext = (map) => {
  const seen = new Set();
  const stack = [...map.roots].reverse().map(name => ({name, path: [name]}));

  while(stack.length){
    const {name, path} = stack.pop();
    if(seen.has(name)) continue;
    seen.add(name);

    const item = getFunction(map, name);
    if(item.state === 'library') continue;
    if(['pending', 'active', 'blocked'].includes(item.state)) return {name, path, ...item};

    for(const call of [...item.calls].reverse()){
      if(!seen.has(call)) stack.push({name: call, path: [...path, call]});
    }
  }

  return null;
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
  if(map.active !== name) throw new Error(map.active ? `Finish ${map.active} first, ${name} is not its turn.` : `${name} is not active, ask for the next function.`);
  return getFunction(map, name);
};

export const rebuildRead = (file) => readJson(file, emptyMap());

// roots puede crecer despues con callbacks, hilos y tablas virtuales; skip son prefijos de librerias que pone el usuario
export const rebuildStart = (file, roots, skip = []) => change(file, (map) => {
  map.skip = [...new Set([...map.skip, ...skip.filter(Boolean)])];

  for(const root of roots){
    const name = addFunction(map, root);
    if(!map.roots.includes(name)) map.roots.push(name);
  }
});

// siempre devuelve la misma hasta que se escriba, aunque se cierre el programa en medio
export const rebuildNext = (file) => change(file, (map) => {
  const next = findNext(map);
  if(!next || next.state === 'blocked') return next;
  map.functions[next.name].state = 'active';
  map.active = next.name;
  return {...next, state: 'active'};
});

// calls sale de ida o ghidra, no de lo que diga el modelo
export const rebuildWritten = (file, name, {calls = [], file: source = '', indirect = [], vtables = []} = {}) => change(file, (map) => {
  const item = needActive(map, name);
  if(!source) throw new Error(`${name} has no source file.`);
  // lo que esta en una tabla virtual se alcanza desde quien pone la tabla
  const reached = [...calls, ...vtables.flatMap(table => table.slots)];
  item.calls = [...new Set(reached.map(call => addFunction(map, call)))];
  if(indirect.length) item.indirect = indirect.map(({at, slot}) => ({at, slot}));
  for(const table of vtables) map.vtables[table.address] = {class: table.class, slots: table.slots.map(slot => addFunction(map, slot))};
  item.file = source;
  item.state = 'written';
  map.active = '';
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

// atascada: el recorrido se para en ella hasta que el usuario decida
export const rebuildBlocked = (file, name, why) => change(file, (map) => {
  const item = needActive(map, name);
  if(!why) throw new Error('Say why it is blocked.');
  item.state = 'blocked';
  item.why = why;
  map.active = '';
});

export const rebuildUnblock = (file, name, {library = false} = {}) => change(file, (map) => {
  const item = getFunction(map, name);
  if(item.state !== 'blocked') throw new Error(`${name} is not blocked.`);
  item.state = library ? 'library' : 'pending';
  item.why = '';
});

export const rebuildProgress = (map) => {
  const count = {pending: 0, active: 0, written: 0, verified: 0, blocked: 0, library: 0};
  for(const item of Object.values(map.functions)) count[item.state]++;
  return {...count, total: Object.keys(map.functions).length - count.library, next: findNext(map)};
};

// una casilla dice que posiciones pueden ser, no cual es: hay que probarlo con la clase del objeto
const withCandidates = (map, indirect) => indirect.map(call => ({
  ...call,
  candidates: call.slot === undefined ? [] : Object.values(map.vtables).filter(table => table.slots[call.slot])
    .map(table => ({class: table.class, name: table.slots[call.slot]})).slice(0, 20)
}));

const actions = ['start', 'next', 'written', 'verified', 'blocked', 'unblock', 'progress'];

// ask pregunta a ida y devuelve el json; readSource lee un archivo del proyecto y saveOriginal guarda el pseudo c para comparar
export const runRebuild = async (file, args, {ask, readSource, saveOriginal}) => {
  const {action, name} = args;
  if(!actions.includes(action)) throw new Error(`action must be one of: ${actions.join(', ')}.`);

  if(action === 'start'){
    const program = await ask('START');
    if(program.bits !== 32) throw new Error('Only 32-bit programs for now.');
    const signatures = await ask('LIBS');
    const roots = args.address ? [await ask(`FUNCTION ${args.address}`)] : program.main;
    if(!roots.length) throw new Error('IDA does not know where main is. Ask the user for its address and pass it in address.');
    await rebuildStart(file, roots.map(({name: root, address}) => ({name: root, address})), args.skip || []);
    return {program: program.file, guessedMain: !args.address && program.guessed, libraryFunctions: signatures.library, functions: signatures.functions, ...rebuildProgress(await rebuildRead(file))};
  }

  if(action === 'next'){
    const next = await rebuildNext(file);
    if(!next) return {done: true, ...rebuildProgress(await rebuildRead(file))};
    if(next.state === 'blocked') return {...next, note: 'Blocked. Ask the user what to do with it, do not skip it.'};
    const {asm, ok, ...original} = await ask(`FUNCTION ${next.address}`);
    const originalFile = await saveOriginal(next.name, next.address, original.code || asm.join('\n'));
    // sin hex-rays solo queda el listado para entenderla
    return {...next, originalFile, original: {...original, ...(original.code ? {} : {asm}), indirect: withCandidates(await rebuildRead(file), original.indirect)}};
  }

  if(action === 'written'){
    const map = await rebuildRead(file);
    const {address} = needActive(map, name);
    const original = await ask(`FUNCTION ${address}`);
    checkRebuilt(await readSource(args.file), args.symbol || name, original);
    await rebuildWritten(file, name, {...original, calls: [...original.calls, ...original.taken], file: args.file});
  }

  if(action === 'verified') await rebuildVerified(file, name);
  if(action === 'blocked') await rebuildBlocked(file, name, args.why);
  if(action === 'unblock') await rebuildUnblock(file, name, {library: Boolean(args.library)});
  return rebuildProgress(await rebuildRead(file));
};
