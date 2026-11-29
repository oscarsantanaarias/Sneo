// diez tareas de codigo con verificacion objetiva: el modelo escribe la funcion, nosotros la corremos
export const tareas = [
  {id: 'rle', pide: 'Write a JavaScript function `encode(s)` that run-length encodes a string: "aaabbc" becomes "a3b2c1". Single characters still get their count. Return only the function in a ```js block.',
   prueba: `if(encode("aaabbc") !== "a3b2c1") throw 1; if(encode("") !== "") throw 2; if(encode("x") !== "x1") throw 3;`},
  {id: 'balance', pide: 'Write a JavaScript function `balanced(s)` returning true if the brackets ()[]{} in the string are balanced and correctly nested, ignoring other characters. Return only the function in a ```js block.',
   prueba: `if(balanced("a(b[c]{d})") !== true) throw 1; if(balanced("([)]") !== false) throw 2; if(balanced("(") !== false) throw 3; if(balanced("") !== true) throw 4;`},
  {id: 'merge', pide: 'Write a JavaScript function `mergeRanges(list)` that takes an array of [start,end] pairs and returns them merged and sorted, so [[1,3],[2,6],[8,10]] becomes [[1,6],[8,10]]. Touching ranges like [1,2],[2,3] merge into [1,3]. Return only the function in a ```js block.',
   prueba: `const r = mergeRanges([[1,3],[2,6],[8,10]]); if(JSON.stringify(r) !== "[[1,6],[8,10]]") throw 1; if(JSON.stringify(mergeRanges([[1,2],[2,3]])) !== "[[1,3]]") throw 2; if(JSON.stringify(mergeRanges([])) !== "[]") throw 3;`},
  {id: 'roman', pide: 'Write a JavaScript function `fromRoman(s)` converting a roman numeral string to a number, handling subtractive pairs like IV and CM. Return only the function in a ```js block.',
   prueba: `if(fromRoman("MCMXCIV") !== 1994) throw 1; if(fromRoman("IV") !== 4) throw 2; if(fromRoman("III") !== 3) throw 3; if(fromRoman("LVIII") !== 58) throw 4;`},
  {id: 'flatten', pide: 'Write a JavaScript function `flat(o, prefix)` that flattens a nested object into dotted keys: {a:{b:1},c:2} becomes {"a.b":1,"c":2}. Arrays count as values, not as objects to descend into. Return only the function in a ```js block.',
   prueba: `const r = flat({a:{b:1},c:2}); if(r["a.b"] !== 1 || r.c !== 2) throw 1; const q = flat({a:{b:{c:[1,2]}}}); if(JSON.stringify(q["a.b.c"]) !== "[1,2]") throw 2;`},
  {id: 'binary', pide: 'Write a JavaScript function `firstAtLeast(sorted, target)` doing a binary search that returns the index of the first element >= target, or the array length if none. Return only the function in a ```js block.',
   prueba: `const a=[1,3,3,5,7]; if(firstAtLeast(a,3)!==1) throw 1; if(firstAtLeast(a,4)!==3) throw 2; if(firstAtLeast(a,8)!==5) throw 3; if(firstAtLeast(a,0)!==0) throw 4; if(firstAtLeast([],1)!==0) throw 5;`},
  {id: 'debounce', pide: 'Write a JavaScript function `debounce(fn, ms)` returning a debounced function: calls within ms of each other collapse, and only the last one runs, with its arguments. Return only the function in a ```js block.',
   prueba: `let got=null; const d=debounce(x=>{got=x},20); d(1); d(2); d(3); await new Promise(r=>setTimeout(r,60)); if(got!==3) throw 1;`},
  {id: 'csv', pide: 'Write a JavaScript function `parseLine(line)` that parses one CSV line into an array of fields, handling double-quoted fields that may contain commas and doubled quotes ("" means a literal quote). Return only the function in a ```js block.',
   prueba: `const r = parseLine('a,"b,c","d""e"'); if(r.length!==3) throw 1; if(r[0]!=="a") throw 2; if(r[1]!=="b,c") throw 3; if(r[2]!=='d"e') throw 4;`},
  {id: 'lru', pide: 'Write a JavaScript function `makeLru(limit)` returning an object with get(k) and put(k,v), evicting the least recently used key when over the limit. get returns undefined for a missing key and counts as a use. Return only the function in a ```js block.',
   prueba: `const c=makeLru(2); c.put("a",1); c.put("b",2); c.get("a"); c.put("c",3); if(c.get("b")!==undefined) throw 1; if(c.get("a")!==1) throw 2; if(c.get("c")!==3) throw 3;`},
  {id: 'diff', pide: 'Write a JavaScript function `lcsLength(a, b)` returning the length of the longest common subsequence of two strings. Return only the function in a ```js block.',
   prueba: `if(lcsLength("ABCBDAB","BDCABA")!==4) throw 1; if(lcsLength("","abc")!==0) throw 2; if(lcsLength("abc","abc")!==3) throw 3;`}
];
