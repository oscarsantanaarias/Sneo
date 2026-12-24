import { testRoot } from './setup.js';
import test, { after, before } from 'node:test';
import assert from 'node:assert/strict';
import fs from 'fs';
import path from 'path';
import { memoryAdd, memoryList, memorySearch } from '../memory.js';
import { vectorForget, vectorRecall, vectorRemember } from '../vectormem.js';

const store = path.join(testRoot, 'data', 'vectormem.json');
const realFetch = globalThis.fetch;
let online = true;

// vectores de mentira: gato y felino quedan juntos
before(() => {
  globalThis.fetch = async (url, options) => {
    if(!online) throw new TypeError('fetch failed');
    const text = JSON.parse(options.body).text;
    return new Response(JSON.stringify({embedding: [/gato|felino/.test(text) ? 9 : 0, /carro/.test(text) ? 9 : 0, 1]}));
  };
});

after(() => {
  globalThis.fetch = realFetch;
});

test('memories saved at the same time are all kept', async () => {
  await Promise.all(Array.from({length: 10}, (item, i) => memoryAdd({text: `note ${i}`})));
  await Promise.all(Array.from({length: 10}, (item, i) => vectorRemember({text: `fact ${i}`})));
  assert.equal((await memoryList()).filter(item => /^note/.test(item.text)).length, 10);
  assert.equal(JSON.parse(fs.readFileSync(store)).items.length, 10);
});

test('memory search finds words in any order', async () => {
  await memoryAdd({text: 'the production server uses port 8080'});
  assert.match((await memorySearch({query: 'port server'}))[0].text, /8080/);
  assert.equal((await memorySearch({query: 'zebra'})).length, 0);
});

test('without the embedding model the text is kept and found by words, and by meaning later', async () => {
  online = false;
  const saved = await vectorRemember({text: 'el gato duerme en la silla'});
  assert.equal(saved.saved, true);
  const words = await vectorRecall({query: 'gato'});
  assert.equal(words.results[0].id, saved.id);
  assert.match(words.note, /search model/);
  online = true;
  assert.equal((await vectorRecall({query: 'felino'})).results[0].id, saved.id);
});

test('a long text is kept whole and forgotten whole', async () => {
  const saved = await vectorRemember({text: 'x'.repeat(9000)});
  const mine = JSON.parse(fs.readFileSync(store)).items.filter(item => item.id === saved.id);
  assert.equal(mine.map(item => item.text).join('').length, 9000);
  assert.equal((await vectorForget({id: saved.id})).removed, 3);
});

test('a damaged file is set aside instead of overwritten', async () => {
  fs.writeFileSync(store, '{"items": [{"id": "1", "text": "cut');
  await vectorRemember({text: 'new one'});
  assert.equal(JSON.parse(fs.readFileSync(store)).items.length, 1);
  assert.equal(fs.readdirSync(path.dirname(store)).filter(name => /^vectormem\.json\.broken-/.test(name)).length, 1);
});
