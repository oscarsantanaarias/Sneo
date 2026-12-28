// lo reconstruido tiene que ser codigo de verdad: ni ensamblador ni funciones vacias ni pendientes
const assembly = /\b(__asm__|__asm|_asm|asm|__emit|_emit|naked)\b/;
// restos del pseudo c de ida: eso es copiarlo, no reconstruirlo
const copied = /\b(__thiscall|__usercall|__userpurge|_DWORD|_BYTE|_WORD|_QWORD|_OWORD|(LO|HI)(BYTE|WORD|DWORD)|COERCE_\w+|LABEL_\d+|m128\w*|dword_[0-9A-F]+|byte_[0-9A-F]+|off_[0-9A-F]+|sub_[0-9A-F]+)\b/;
const unfinished = /\b(TODO|FIXME|XXX|stub(bed)?|placeholder|unimplemented|not (yet )?implemented|sin implementar|omitted for brevity)\b/i;

const noStrings = (text) => text.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])+'/g, part => part[0] === '/' ? ' ' : '0');

const closing = (text, start, open, close) => {
  let depth = 0;
  for(let i = start; i < text.length; i++){
    if(text[i] === open) depth++;
    if(text[i] === close && --depth === 0) return i;
  }
  return -1;
};

// Unit::hit(int) se busca como hit
const shortName = (name) => name.replace(/\(.*$/, '').split('::').pop().trim().split(/\s+/).pop();

const escapes = {n: '\n', r: '\r', t: '\t', 0: '\0'};

// textos del codigo ya sin escapes, los pegados cuentan como uno
const textsOf = (source) => {
  const plain = source.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*|"(?:\\.|[^"\\\n])*"/g, part => part[0] === '/' ? ' ' : part);
  return new Set([...plain.matchAll(/"(?:\\.|[^"\\\n])*"(?:\s*"(?:\\.|[^"\\\n])*")*/g)].map(match => match[0].replace(/^"|"$/g, '').replace(/(?<!\\)"\s*"/g, '')
    .replace(/\\(.)/g, (all, letter) => escapes[letter] ?? letter)));
};

// los que pone la libreria de c++ no se escriben a mano
const runtimeText = /^((vector|string|deque|list|map\/set|unordered_map\/set)(<\w+>)? too long|invalid [\w ]+|bad [\w ]+|unknown exception)$/;

export const checkTexts = (sources, name, original) => {
  const have = textsOf(sources);
  const missing = (original.strings || []).filter(text => text && !runtimeText.test(text) && !have.has(text));
  if(missing.length) throw new Error(`${name}: these strings of the original are missing or changed in your source. Copy each one exactly, counting the spaces:\n${missing.slice(0, 20).map(text => JSON.stringify(text)).join('\n')}`);
  // las filas vacias de una tabla tambien cuentan
  const blank = (original.strings || []).filter(text => !text).length;
  const written = [...sources.matchAll(/(?<!["\\])""(?!")/g)].length;
  if(blank > 1 && written < blank) throw new Error(`${name}: the original has ${blank} empty strings "" and your source has ${written}. They are empty rows of a table: write them as "", in their place.`);
};

const asFloat = (value) => {
  const bits = new DataView(new ArrayBuffer(4));
  bits.setInt32(0, value | 0);
  return bits.getFloat32(0);
};

// ida ensena -11.5 como -1053294592 y 990 como 0x3DE; el modelo no los convierte bien de cabeza
export const readableNumbers = (code) => String(code || '').replace(/(?<![\w.])(-?\d{9,10}|0x[0-9A-Fa-f]{2,4}u?)(?![\w.])/g, (all) => {
  if(all.startsWith('0x')) return `${all} /* ${parseInt(all, 16)} */`;
  const exact = asFloat(Number(all));
  const value = Number(exact.toPrecision(7));
  const nice = Math.fround(value) === exact && Math.abs(value) >= 0.0001 && Math.abs(value) < 1e6 && String(Math.abs(value)).length <= 7;
  return nice ? `${all} /* ${value} as float */` : all;
});

// numeros que tienen que salir: los decimales y los que se pasan a otra funcion del programa
const neededNumbers = ({code, calls}) => {
  // el tamano de un new lo pone el compilador
  const allocators = new Set(calls.filter(call => /size_t/i.test(call.type || '')).map(call => call.name));
  const text = noStrings(code || '');
  const readable = readableNumbers(text);
  const floats = [...readable.matchAll(/\/\* (-?[\d.]+) as float \*\//g), ...text.matchAll(/(?<![\w.])(\d+\.\d+)/g)].map(match => Math.abs(Number(match[1])));
  const passed = [...text.matchAll(/\b(sub_\w+)\((?:\([\w *]+\))?(0x[0-9A-Fa-f]{2,4}|\d{2,5})u?\)/g)].filter(match => !allocators.has(match[1])).map(match => Number(match[2]));
  return [...new Set([...floats, ...passed])].filter(value => value > 1);
};

// CreateWindowA y CreateWindowExA son la misma llamada
const apiName = (name) => name.replace(/^_+(imp_+)?/, '').replace(/@\d+$/, '').replace(/(Ex)?[AW]?$/, '');

// las pone el compilador al copiar o vaciar una estructura, al lanzar o al crear: en c++ no siempre se escriben
const compilerCall = /^_*(imp_+)?(mem(set|cpy|move)|strlen|purecall|CxxThrowException|CxxFrameHandler\d?|ftol\w*|except_handler\w*|\?\?.*|operator (new|delete).*)$/;

export const checkSame = (sources, name, original, map = null) => {
  const code = noStrings(sources);
  const words = new Set([...code.matchAll(/\b[A-Za-z_]\w+/g)].map(match => apiName(match[0])));
  const calls = [...new Set(original.calls.filter(call => call.import && !compilerCall.test(call.name)).map(call => call.name))].filter(call => !words.has(apiName(call)));
  if(calls.length) throw new Error(`${name}: the original calls ${calls.join(', ')} and your source never does.`);

  const have = [...code.matchAll(/(?<![\w.])(0x[0-9A-Fa-f]+|\d+(?:\.\d*)?(?:e-?\d+)?|\.\d+)/g)].map(match => Number(match[1]));
  const lost = neededNumbers(original).filter(value => !have.some(mine => Math.abs(mine - value) <= value * 1e-6));
  if(lost.length) throw new Error(`${name}: these numbers of the original are not in your source: ${lost.join(', ')}. The notes in the pseudo-C give the real value of each one.`);

  const origCode = original.code || '';
  if(!origCode) return;

  // 1. Raw pointer-arithmetic arguments (e.g. sub_1455DD794(a2, a3, a1 + 16)) must pass '&' in C++
  const origNoDerefs = origCode.replace(/\*\(\s*_(?:BYTE|WORD|DWORD|QWORD)\s*\*\)\s*\(\s*a\d+\s*\+\s*(?:0x[0-9A-Fa-f]+|\d+)\s*\)/g, '__DEREF__');
  const fnBody = findBody(code, (map && map.functions && map.functions[name] && map.functions[name].symbol) || name) || code;
  for(const match of origNoDerefs.matchAll(/\b(sub_[0-9A-Fa-f]+)\s*\(([^;\r\n]*\ba\d+\s*\+\s*(?:0x[0-9A-Fa-f]+|\d+)[^;\r\n]*)\)/g)){
    const callee = match[1];
    const argsRaw = match[2];
    const calleeSym = (map && map.functions && map.functions[callee] && map.functions[callee].symbol) || callee;
    const callMatch = new RegExp(`\\b${calleeSym.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}\\s*\\(([^;]*?)\\)`).exec(fnBody);
    if(callMatch && !callMatch[1].includes('&')){
      throw new Error(`${name}: the original passes a pointer (${argsRaw}) to ${callee}, but your source calls ${calleeSym}(${callMatch[1].trim()}) without '&'. Pass the address, not the value.`);
    }
  }

  // 2. Vtable byte-offset slot check (e.g. + 96LL -> vtable[12])
  for(const match of origCode.matchAll(/\*\(\s*_QWORD\s*\*\)\s*\w+(?:\[\d+\])?\s*\+\s*(\d+)LL/g)){
    const byteOff = Number(match[1]);
    if(byteOff % 8 === 0){
      const slot = byteOff / 8;
      if(!new RegExp(`vtable\\s*\\[\\s*${slot}\\s*\\]`).test(fnBody)){
        throw new Error(`${name}: the original calls vtable byte offset +${byteOff} (slot ${slot}), not found as vtable[${slot}] in your source.`);
      }
    }
  }

  // 3. Signed LOBYTE constant sign-extension check (e.g. LOBYTE(a2) = -120 -> 0x88, not static_cast<uint64_t>(-120))
  for(const match of origCode.matchAll(/LOBYTE\s*\([^)]+\)\s*=\s*(-\d+)/g)){
    const negVal = Number(match[1]);
    const hex = `0x${(negVal & 0xFF).toString(16).toUpperCase().padStart(2, '0')}`;
    if(new RegExp(`static_cast<\\s*(?:std::)?uint64_t\\s*>\\(\\s*${negVal}\\s*\\)`).test(fnBody)){
      throw new Error(`${name}: the original sets LOBYTE = ${negVal} (${hex}), but your source uses static_cast<std::uint64_t>(${negVal}) which sign-extends all upper bits. Use uint8_t / ${hex}.`);
    }
  }
};

// lo que ocupa una casilla de una vtable se llama desde fuera por ella, suelto no lo llamaria nadie
export const checkVirtual = (sources, name) => {
  const method = shortName(name).replace(/[^\w~]/g, '');
  const code = noStrings(sources);
  if(!new RegExp(`\\bvirtual\\b[^;{}]*${method}\\s*\\(|(?<![\\w~])${method}\\s*\\([^;{}]*\\)[^;{}]*\\boverride\\b`).test(code)) throw new Error(`${name} is in a vtable, so it has to be a virtual method (virtual or override) with the same parameters in every class of the family.`);
};

const findBody = (code, name) => {
  const symbol = shortName(name).replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
  for(const match of code.matchAll(new RegExp(`(?<![\\w~.])${symbol}\\s*\\(`, 'g'))){
    const before = code.slice(0, match.index).split(/[;{}]/).pop();
    if(/\?|\breturn\b/.test(before)) continue;
    const end = closing(code, match.index + match[0].length - 1, '(', ')');
    if(end < 0) continue;
    const rest = code.slice(end + 1).replace(/^(\s|const\b|noexcept\b|override\b|final\b)+/, '');
    // la lista de un constructor ya es codigo
    if(/^:\s*[\w:<>]+\s*[({]/.test(rest)) return 'init';
    if(/^=\s*default/.test(rest)) return '';
    if(rest[0] === '{') return rest.slice(1, closing(rest, 0, '{', '}')).trim();
  }
  return null;
};

const isEmpty = (body) => /^[\s;]*(return\s*\(?\s*(-?\w+)?\s*\)?\s*;)?[\s;]*$/.test(body) && !/return\s*\(?\s*(?!true|false|null|nullptr|NULL|TRUE|FALSE)[a-z_A-Z]/.test(body);

export const checkRebuilt = (source, name, original) => {
  const code = noStrings(source);
  if(assembly.test(code)) throw new Error(`${name}: assembly is not allowed, write it in C or C++.`);
  const ignored = /\(void\)\s*(\w+)\s*;/.exec(code);
  if(ignored) throw new Error(`${name}: "${ignored[0]}" hides something that was not written. Do what the original does with ${ignored[1]}.`);
  const leftover = copied.exec(code);
  if(leftover) throw new Error(`${name}: "${leftover[0]}" is decompiler output. Write normal C++: classes with methods and named fields, real names for functions and globals. Declare in rebuild.h under its new name what is not written yet.`);
  const mark = unfinished.exec(source.replace(/"(?:\\.|[^"\\\n])*"/g, '0'));
  if(mark) throw new Error(`${name}: "${mark[0]}" found, the function has to be complete.`);

  const body = findBody(code, name);
  if(body === null) throw new Error(`${name}: its body is not in that file. If it has another name there, pass it in symbol.`);
  if(!isEmpty(body)) return;

  // vacia solo vale si la original tampoco hace nada, o es un destructor que solo pone su tabla
  const first = (original.code || '').indexOf('{');
  const originalEmpty = first >= 0 ? isEmpty(noStrings(original.code.slice(first + 1, original.code.lastIndexOf('}')))) : (original.asm || []).length <= 3;
  const plainDestructor = shortName(name).startsWith('~') && !original.calls.length && !original.indirect.length;
  if(!originalEmpty && !plainDestructor) throw new Error(`${name} is empty and the original is not. Write what it really does.`);
};
