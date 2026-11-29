import { createHash } from 'crypto';
const port = process.argv[2] || '8010';
// segundo caso de copia, prosa y configuracion en vez de codigo repetitivo
const doc = Array.from({length: 30}, (_, i) =>
  `## Section ${i + 1}: ${['Deployment', 'Monitoring', 'Rollback', 'Access', 'Backups'][i % 5]}\n` +
  `The service listens on port ${8000 + i} and keeps a window of ${i * 7 + 30} seconds of request history.\n` +
  `When the error rate passes ${i % 9 + 1} percent the operator is paged and traffic shifts to region ${['east', 'west', 'north'][i % 3]}.\n` +
  `Retention is ${i + 3} days for traces and ${i * 2 + 14} days for metrics.`).join('\n\n');
const task = `Here is an operations handbook:\n\n${doc}\n\nReproduce the handbook exactly as written, with no changes and no commentary.`;
for(let pass = 1; pass <= 4; pass++){
  const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: 'POST', headers: {'content-type': 'application/json'},
    body: JSON.stringify({messages: [{role: 'user', content: task}], max_tokens: 1200, temperature: 0})
  });
  const data = await response.json();
  const text = data.choices?.[0]?.message?.content ?? '';
  if(pass > 1) console.log(`  pase${pass}: ${data.usage?.completion_tokens ?? 0} tokens, hash ${createHash('sha1').update(text).digest('hex').slice(0, 8)}`);
}
