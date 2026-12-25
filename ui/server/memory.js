import { paths } from './config.js';
import { cleanText, makeId, readMemory, updateJson } from './storage.js';

// de las palabras buscadas, cuantas salen en el texto: de 0 a 1
export const wordScore = (query, text) => {
  const words = [...new Set(String(query).toLowerCase().match(/[\p{L}\p{N}_]{2,}/gu) || [])];
  const low = String(text).toLowerCase();
  return words.length ? words.filter(word => low.includes(word)).length / words.length : 0;
};

const common = new Set(('para como esto esta este estos estas pero porque cuando donde quiero quieres puede puedes hacer hace tiene tengo sobre todo todos nada algo ahora luego entonces mismo cada desde hasta entre muy bien solo sino algun alguna usar usando '
  + 'that this these those with from have what when where which your will would could should about there their then than them into some make does want need like just also only very using used user project file files code').split(' '));

const topicWords = (text) => new Set((String(text).toLowerCase().match(/[\p{L}\p{N}_]{4,}/gu) || []).filter(word => !common.has(word)));

// las preferencias van siempre; lo demas solo si habla de lo mismo que se pregunta, para que un tema nuevo empiece limpio
export const pickMemories = (items, asked) => {
  const words = topicWords(asked);
  const picked = [];
  let size = 0;

  for(const item of items){
    const tags = (item.tags || []).map(tag => tag.toLowerCase());
    const shared = [...topicWords(`${item.text} ${tags.join(' ')}`)].filter(word => words.has(word));
    const wanted = tags.some(tag => /^(prefer|preferencia)/.test(tag)) || shared.length >= 2 || shared.some(word => tags.includes(word));
    if(!wanted || size + item.text.length > 3000) continue;
    picked.push(item);
    size += item.text.length;
    if(picked.length === 8) break;
  }

  return picked;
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
