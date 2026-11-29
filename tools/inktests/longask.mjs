import { createHash } from 'crypto';
const port = process.argv[2] || '8010';
const task = 'Write a detailed technical reference on transformer inference. Cover: tokenization, embeddings, rotary position encoding, grouped query attention, the key value cache and how it grows, sliding window attention, mixture of experts routing, quantization formats and their trade-offs, speculative decoding, and how memory bandwidth bounds single stream decoding. Explain each with concrete numbers and worked arithmetic. Write at least twenty paragraphs and do not summarize early.';
for(let pass = 1; pass <= 4; pass++){
  const began = Date.now();
  const response = await fetch(`http://127.0.0.1:${port}/v1/chat/completions`, {
    method: 'POST',
    headers: {'content-type': 'application/json'},
    body: JSON.stringify({messages: [{role: 'user', content: task}], max_tokens: 1200, temperature: 0})
  });
  const data = await response.json();
  const text = data.choices?.[0]?.message?.content ?? '';
  if(pass > 1) console.log(`  pase${pass}: ${data.usage?.completion_tokens ?? 0} tokens, ${((Date.now() - began) / 1000).toFixed(1)} s pared, hash ${createHash('sha1').update(text).digest('hex').slice(0, 8)}`);
}
