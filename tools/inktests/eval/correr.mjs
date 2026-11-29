import { tareas } from './tareas.mjs';
import { writeFileSync, mkdirSync } from 'fs';
import { execFileSync } from 'child_process';
import { tmpdir } from 'os';
import { join } from 'path';

const port = process.argv[2] || '8010';
const etiqueta = process.argv[3] || 'modelo';
const dir = join(tmpdir(), 'evalcodigo', etiqueta);
mkdirSync(dir, { recursive: true });

const saca = texto => {
  const m = texto.match(/```(?:js|javascript)?\s*([\s\S]*?)```/);
  return m ? m[1].trim() : texto.trim();
};

let pasan = 0;
const detalle = [];
for(const t of tareas){
  let codigo = '', fallo = '';
  try {
    const r = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
      method: 'POST', headers: {'content-type': 'application/json'},
      body: JSON.stringify({messages: [{role: 'user', content: t.pide}], max_tokens: 1400, temperature: 0})
    });
    const d = await r.json();
    codigo = saca(d.choices?.[0]?.message?.content ?? '');
  } catch(e){ fallo = 'sin respuesta'; }
  if(!codigo) fallo = fallo || 'vacio';
  const archivo = join(dir, t.id + '.mjs');
  writeFileSync(archivo, `${codigo}\n\n(async () => { ${t.prueba} })().then(() => console.log('BIEN'), e => { console.log('MAL ' + e); process.exit(1); });\n`);
  if(!fallo){
    try {
      const salida = execFileSync(process.execPath, [archivo], { timeout: 10000, encoding: 'utf8' });
      if(salida.includes('BIEN')) pasan++; else fallo = 'assert';
    } catch(e){ fallo = (e.stdout || e.message || '').toString().split('\n').find(l => l.includes('MAL') || l.includes('Error')) || 'error'; }
  }
  detalle.push(`  ${fallo ? 'MAL ' : 'BIEN'} ${t.id}${fallo ? '  (' + fallo.slice(0, 60) + ')' : ''}`);
}
console.log(detalle.join('\n'));
console.log(`${etiqueta}: ${pasan} de ${tareas.length}`);
