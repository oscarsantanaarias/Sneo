// mide en tokens reales, no en caracteres: manda el mismo contenido en json y en toon y compara prompt_tokens
import { encode } from '@toon-format/toon';
const port = process.argv[2] || '8010';

const listado = { files: Array.from({length: 40}, (_, i) => ({
  path: `src/components/Panel${i}.jsx`, size: 1200 + i * 37, modified: '2026-11-29T08:00:00Z', kind: 'file' })) };
const busqueda = { matches: Array.from({length: 25}, (_, i) => ({
  file: 'ui/server/agents.js', line: 100 + i * 7, text: '  const result = await runTool(name, callArgs);' })) };
const esquema = { type: 'function', function: { name: 'edit_file', description: 'Replace an exact string in a file',
  parameters: { type: 'object', properties: {
    path: { type: 'string', description: 'Absolute path to the file' },
    old: { type: 'string', description: 'Exact text to replace, must be unique' },
    new: { type: 'string', description: 'Replacement text' },
    all: { type: 'boolean', description: 'Replace every occurrence' } }, required: ['path', 'old', 'new'] } } };
const llamada = { tool: 'edit_file', args: { path: 'F:/AI Projects/MiMotor/src/gemma4run.h', old: 'verifyLimit = 16;', new: 'verifyLimit = std::min(b.everyCap, chunk);', all: false } };

const cuenta = async (texto) => {
  const r = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: 'POST', headers: {'content-type': 'application/json'},
    body: JSON.stringify({messages: [{role: 'user', content: texto}], max_tokens: 1, temperature: 0})
  });
  const d = await r.json();
  return d.usage?.prompt_tokens ?? -1;
};

// el marco del chat suma tokens fijos: lo mido con un mensaje vacio y lo resto
const base = await cuenta('');
console.log(`marco del chat: ${base} tokens, se resta de todo\n`);
for(const [nombre, obj] of [['listado de 40 archivos', listado], ['25 coincidencias', busqueda], ['esquema de herramienta', esquema], ['llamada a herramienta', llamada]]){
  const j = JSON.stringify(obj), t = encode(obj);
  const tj = await cuenta(j) - base, tt = await cuenta(t) - base;
  const car = 100 * (1 - t.length / j.length), tokens = 100 * (1 - tt / tj);
  console.log(`${nombre.padEnd(24)} JSON ${String(tj).padStart(5)} tok   TOON ${String(tt).padStart(5)} tok   ahorro real ${tokens.toFixed(0)}%   (en caracteres decia ${car.toFixed(0)}%)`);
}
