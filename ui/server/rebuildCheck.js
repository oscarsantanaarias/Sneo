// lo reconstruido tiene que ser codigo de verdad: ni ensamblador ni funciones vacias ni pendientes
const assembly = /\b(__asm__|__asm|_asm|asm|__emit|_emit|naked)\b/;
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
