import { createHash } from 'crypto';
const port = process.argv[2] || '8010';
// un prompt largo con codigo para que el camino de copia del prompt se dispare, que es lo que rompia
const code = Array.from({length: 40}, (_, i) => `function step${i}(value, limit) {\n  if(value > limit) return limit;\n  const scaled = value * ${i + 2} + ${i};\n  return scaled < 0 ? 0 : scaled;\n}`).join('\n\n');
const task = `Here is a module:\n\n\`\`\`js\n${code}\n\`\`\`\n\nRepeat the whole module back to me exactly as it is, with no changes and no commentary.`;
for(let pass = 1; pass <= 4; pass++){
  const began = Date.now();
  const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: 'POST', headers: {'content-type': 'application/json'},
    body: JSON.stringify({messages: [{role: 'user', content: task}], max_tokens: 1200, temperature: 0})
  });
  const data = await response.json();
  const message = data.choices?.[0]?.message || {};
  const text = message.content ?? '';
  const error = data.error ? JSON.stringify(data.error).slice(0, 160) : (data.choices?.[0]?.finish_reason === 'error' ? 'finish_reason error' : '');
  console.log(`  pase${pass}: ${data.usage?.completion_tokens ?? 0} tokens, ${((Date.now() - began) / 1000).toFixed(1)} s${error ? '  ERROR ' + error : ''}  hash ${createHash('sha1').update(text).digest('hex').slice(0, 8)}`);
}
