import { paths } from './config.js';
import { cleanText, makeId, readMemory, updateJson } from './storage.js';

// de las palabras buscadas, cuantas salen en el texto: de 0 a 1
export const wordScore = (query, text) => {
  const words = [...new Set(String(query).toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [])];
  const low = String(text).toLowerCase();
  return words.length ? words.filter(word => low.includes(word)).length / words.length : 0;
};

export const memoryAdd = async ({text, tags}) => {
  const item = {
    id: makeId(),
    text: cleanText(text),
    tags: Array.isArray(tags) ? tags.map(cleanText).filter(Boolean) : [],
    createdAt: new Date().toISOString()
  };

  if(!item.text){
    throw new Error('memory text required');
  }

  await updateJson(paths.memoryFile, {items: []}, data => {
    data.items = [item, ...(data.items || [])].slice(0, 500);
  });

  return item;
};

export const memorySearch = async ({query}) => {
  const data = await readMemory();
  const cleanQuery = cleanText(query).toLowerCase();

  if(!cleanQuery){
    return data.items.slice(0, 50);
  }

  const scored = data.items.map(item => {
    const text = `${item.text} ${(item.tags || []).join(' ')}`.toLowerCase();
    return {item, score: text.includes(cleanQuery) ? 2 : wordScore(cleanQuery, text)};
  });

  return scored.filter(row => row.score >= 0.5).sort((a, b) => b.score - a.score).slice(0, 50).map(row => row.item);
};

export const memoryList = async () => {
  const data = await readMemory();
  return data.items.slice(0, 100);
};
