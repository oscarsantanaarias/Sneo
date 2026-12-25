import test from 'node:test';
import assert from 'node:assert/strict';
import { pickMemories } from '../memory.js';

const items = [
  {text: 'The packet cipher of the game server uses a rolling key', tags: ['s4league']},
  {text: 'Answer in Spanish and keep it short', tags: ['preference']},
  {text: 'The portfolio login form lives in login.cfm', tags: ['portfolio']}
];
const texts = (asked) => pickMemories(items, asked).map(item => item.tags[0]);

test('a new topic only gets the preferences', () => {
  assert.deepEqual(texts('como hago una tarta de manzana para el server de mi casa'), ['preference']);
});

test('the same topic gets its memory back', () => {
  assert.deepEqual(texts('revisa el packet cipher otra vez'), ['s4league', 'preference']);
  assert.deepEqual(texts('sigamos con el portfolio'), ['preference', 'portfolio']);
});

test('it never takes more than a small piece of the window', () => {
  const many = Array.from({length: 100}, () => ({text: 'cipher packet '.repeat(50), tags: []}));
  const picked = pickMemories(many, 'cipher packet');
  assert.ok(picked.length && picked.length <= 8 && picked.reduce((sum, item) => sum + item.text.length, 0) <= 3000);
});
