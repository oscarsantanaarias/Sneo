const port = process.argv[2] || '8010';
const task = 'Explain how a mixture of experts transformer decides which experts handle each token, why the router is trained with a load balancing loss, and what changes when the model runs one token at a time instead of a batch. Write at least six paragraphs with concrete numbers.';
for(let pass = 1; pass <= 5; pass++){
  const began = Date.now();
  const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: 'POST',
    headers: {'content-type': 'application/json'},
    body: JSON.stringify({messages: [{role: 'user', content: task}], max_tokens: 1500, temperature: 0.6, top_p: 0.95, top_k: 20, seed: 7})
  });
  const data = await response.json();
  const usage = data.usage || data.error || {};
  const seconds = (Date.now() - began) / 1000;
  console.log(`pass${pass}: ${seconds.toFixed(1)} s, ${(usage.completion_tokens / seconds).toFixed(1)} tok/s wall, ${usage.completion_tokens} tokens`);
}
