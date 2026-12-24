import path from 'path';
import { paths } from './config.js';
import { wordScore } from './memory.js';
import { getEmbedding } from './meaning.js';
import { cleanText, makeId, readJson, updateJson } from './storage.js';

const storePath = path.join(paths.dataDir, 'vectormem.json');
const pieceSize = 3000;
const noVectors = 'Search by meaning is off: the search model did not answer (Sneo downloads it the first time, 274 MB, and the engine must be open). Matched by words instead.';

const cosine = (a, b) => {
  let dot = 0;
  let na = 0;
  let nb = 0;

  for(let i = 0; i < a.length; i++){
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }

  return dot / (Math.sqrt(na) * Math.sqrt(nb) || 1);
};

// el texto se guarda siempre; si el modelo de embeddings no contesta queda sin vector y se completa al buscar
export const vectorRemember = async ({text, tags}) => {
  const clean = cleanText(text);

  if(!clean){
    throw new Error('text requerido');
  }

  const id = makeId();
  const items = [];
  let failed = false;

  for(let at = 0; at < clean.length; at += pieceSize){
    const piece = clean.slice(at, at + pieceSize);
    const vec = failed ? null : await getEmbedding(`search_document: ${piece}`).catch(() => null);
    failed = !vec;
    items.push({id, text: piece, tags: Array.isArray(tags) ? tags.map(String) : [], vec});
  }

  const total = await updateJson(storePath, {items: []}, data => {
    data.items = [...(data.items || []), ...items];
    return data.items.length;
  });

  return {saved: true, id, total, ...(failed ? {note: 'Saved. Search by meaning will include it when the embedding model answers.'} : {})};
};

// los que se guardaron sin vector, unos pocos por busqueda para no hacer esperar
const fillVectors = async (items) => {
  const made = new Map();

  for(const item of items.filter(entry => !entry.vec).slice(0, 16)){
    const vec = await getEmbedding(`search_document: ${item.text}`).catch(() => null);
    if(!vec) break;
    item.vec = vec;
    made.set(`${item.id}|${item.text}`, vec);
  }

  if(made.size){
    await updateJson(storePath, {items: []}, data => {
      for(const item of data.items || []) item.vec = item.vec || made.get(`${item.id}|${item.text}`) || null;
    });
  }
};

export const vectorRecall = async ({query, k}) => {
  const clean = cleanText(query);

  if(!clean){
    throw new Error('query requerido');
  }

  const items = (await readJson(storePath, {items: []})).items || [];

  if(!items.length){
    return {results: [], note: 'La memoria vectorial esta vacia. Usa vector_remember para guardar cosas.'};
  }

  const queryVec = await getEmbedding(`search_query: ${clean}`).catch(() => null);
  const limit = Math.min(10, Math.max(1, Number(k) || 5));
  if(queryVec) await fillVectors(items);

  const ranked = items
    .map(item => ({
      id: item.id,
      text: item.text,
      tags: item.tags,
      score: Number((queryVec && item.vec ? cosine(queryVec, item.vec) : wordScore(clean, `${item.text} ${(item.tags || []).join(' ')}`)).toFixed(3))
    }))
    .filter(item => queryVec || item.score > 0)
    .sort((a, b) => b.score - a.score)
    .slice(0, limit);

  return {results: ranked, ...(queryVec ? {} : {note: noVectors})};
};

export const vectorForget = async ({id}) => {
  return await updateJson(storePath, {items: []}, data => {
    const before = (data.items || []).length;
    data.items = (data.items || []).filter(item => item.id !== cleanText(id));
    return {removed: before - data.items.length, total: data.items.length};
  });
};
