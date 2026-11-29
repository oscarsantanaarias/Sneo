import { createHash } from 'crypto';
const port = process.argv[2] || '8010';
const task = 'Explain how a mixture of experts transformer decides which experts handle each token, why the router is trained with a load balancing loss, and what changes when the model runs one token at a time instead of a batch. Write at least six paragraphs with concrete numbers.';
let last = {};
for(let pass = 1; pass <= 2; pass++){
  const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: 'POST',
    headers: {'content-type': 'application/json'},
    body: JSON.stringify({messages: [{role: 'user', content: task}], max_tokens: 600, temperature: 0})
  });
  const data = await response.json();
  const text = data.choices?.[0]?.message?.content ?? '';
  last = {tokens: data.usage?.completion_tokens ?? 0, hash: createHash('sha1').update(text).digest('hex').slice(0, 8)};
}
console.log(`${last.tokens} ${last.hash}`);
