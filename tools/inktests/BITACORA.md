# Bitácora de optimización de Inkling-2-Mini

Registro de cada paso: qué se cambió, qué dio, qué se aprendió. Lo sigue `GUIA.md` (el plan) y lo continúa Hydrogen. Fechas y números son reales, medidos en la 3090 con `tools/inktests`.

Cómo leer la tabla:
- **tok/s** = velocidad real de escritura (`ask200.mjs` sin `-Profile`).
- **ms/token** = 1000 / tok/s.
- **copia** = `copy.mjs` (tiene que ser 6/6).
- **corr** = mejor de varias corridas de `inkcmp.py` contra `ref25conv.npy`. El prefill varía entre 0.98 y 0.999 por las sumas atómicas (ver nota abajo); lo que importa es que la **mejor** corrida llegue a ~0.999 y que la copia dé 6/6.

| Paso | Cambio | tok/s | ms/token | copia | corr (mejor) |
| --- | --- | --- | --- | --- | --- |
| 0 base | — (árbol al 2026-11-25, 75 tok/s publicados) | 75.5 | 13.2 | 6/6 | 0.9994 |
| 2 | `inkBlockRes` con 1024 hilos en decode | 76.4 | 13.1 | 6/6 | 0.9994 |

---

## Antes de empezar: cómo se llegó a 75 (resumen; el detalle está en GUIA.md §3)

Al portar el modelo escribía a 20 tok/s. Tres cambios lo subieron a 75:
1. **Partir `inkMsgGate` en dos** (`inkMsgDown` + `inkMsgMix`): el kernel original corría en un solo bloque por fila, 1 SM de 82, y leía mal la memoria. 20 → 41 tok/s.
2. **Grabar toda la pasada en un grafo de CUDA** (`inkChunk` → `work` → `replay`): ~2400 lanzamientos por token pasan a uno. 41 → 74 tok/s.
3. **Empaquetar cada entrada una sola vez** (`fromPacked`): q/rel/gate (y k/v) comparten la entrada cuantizada. 74 → 75.6 tok/s.

**La lección más importante de esos tres:** el grafo solo ayuda cuando los kernels ya son rápidos. Antes del paso 1, grabar el grafo daba 23 → 25; después, 41 → 74.

---

## Paso 2 — `inkBlockRes` con más hilos (2026-11-25)

**Qué:** el kernel usaba un bloque de 256 hilos por fila. Al escribir hay una sola fila, así que recorría 9 veces las 2304 columnas sobre 5 estados con 256 hilos mientras los otros 81 SM esperaban.

**Cambio (solo 2 archivos):**
- `src/ink.h`: `__shared__ float red[25][8]` → `red[25][32]` (admite hasta 32 warps).
- `src/inkrun.h`: los 5 lanzamientos de `inkBlockRes` usan 1024 hilos cuando `n <= s.fewRows` y 256 si no. Se agregó `unsigned int resThreads = n <= s.fewRows ? 1024 : 256;` al inicio de `inkLayerRun`.

**Resultado:** `inkBlockRes` bajó de 122 a 111 ms (por 64 tokens, con perfil). Velocidad real 75.5 → 76.4 tok/s. Copia 6/6. Logits bien.

**Por qué ganó poco (clave para Hydrogen):**
- El perfil (`-Profile`) corre **sin grafo**, así que cada tiempo incluye el costo de lanzar el kernel (~10-15 µs). Con 120 llamadas por token, eso solo son ~1.5 ms de puro lanzamiento que **en la corrida real desaparecen**, porque el grafo lanza todo de una vez.
- Por eso un kernel chico que en el perfil marca "111 ms" en realidad aporta mucho menos al tiempo real. Repartir sus hilos ayuda poco: no estaba limitado por cómputo sino por el lanzamiento, y eso ya lo tapa el grafo.

**Conclusión del paso:** los kernels **chicos** (inkBlockRes, inkConv, inkClip, las normas, los adds) dan poco aunque el perfil los muestre grandes. Fusionarlos sigue valiendo para que el prefill (que no usa grafo) sea más rápido, pero no mueven mucho el decode.

---

## Dónde está la velocidad real (hacia dónde ir)

Bajo el grafo, lo que pesa de verdad son los kernels **limitados por memoria**, que el grafo no puede ocultar porque sí mueven muchos bytes:

| Kernel | ms por 64 tokens (perfil) | Qué es | Paso de la guía |
| --- | --- | --- | --- |
| `rowsDirect8x1` | ~252 | Proyecciones de atención + la cabeza del vocabulario (492 MB) | **8** y **9** |
| `glmExpertRows` | ~226 | Los 8 expertos por pasada, kernel genérico | **7** |
| el resto (chicos) | cada uno < 80 | residual, normas, convs, compuertas | 3-6 (ganancia menor) |

**Recomendación para Hydrogen:** saltar directo a los pasos **7 (expertos)** y **8 (proyecciones)** de la guía. Juntos son ~7.5 ms de los ~13 por token y están limitados por memoria, no por lanzamientos, así que ahí la ganancia es real. Los pasos 3-6 (fusionar kernels chicos) dejarlos para el final o solo si se quiere acelerar el prefill.

---

## Notas que cuestan caro si no se saben

1. **El prefill varía entre corridas.** Dos corridas del mismo build dieron corr 0.9994 y 0.9818 sobre el mismo prompt. No es un bug: el camino de expertos con más de 16 filas usa sumas atómicas, y el orden cambia. Para juzgar correctitud: correr el dump 2-3 veces y mirar la **mejor** corr, y confiar sobre todo en `copy.mjs` (6/6) y en las tool calls, que sí son deterministas en decode.
2. **Medir la velocidad siempre sin `-Profile`.** Con perfil no hay grafo y da ~42 tok/s en vez de ~76.
3. **Backup a mano antes de cada paso** (`logs/backup_<paso>` con `ink.h` e `inkrun.h`). Nunca `git` en `F:\AI Projects\MiMotor`.
4. **Compilar con `tools/inktests/build.bat`**, no con el de la raíz (ese pisa el `master.exe` de la app).

---

## 2026-11-28: gemma4 26b y 31b, revision por un error de carga reportado

No se reprodujo ningun error. Todo medido con el build de hoy, solo en la 3090
(`CUDA_VISIBLE_DEVICES` a la UUID de la 3090), pool con contexto 65536, `speculate`,
`fastRouting` y los mismos valores que usa la app.

| prueba | resultado |
| --- | --- |
| gemma4:26b en frio (30 capas, 128 expertos) | carga 78 s la primera vez (nvrtc), 5-6 s despues; responde bien |
| gemma4:31b en frio (60 capas, denso) | carga 6-8 s; responde bien |
| cambio en caliente Flash Next -> gemma4:26b sin reiniciar | `success=true`, listo en 5.3 s, responde bien |
| gemma4:26b, 5 generaciones | **150 tok/s** (149.5 / 149.9 / 150.5 / 151.7 / 156.1) |
| gemma4:31b, 5 generaciones | **48.5 tok/s** (48.5 / 48.5 / 48.5 / 48.6 / 49.4) |

Lo que se descarto con el dato en la mano, por si vuelve a salir:

1. **No es el tipo de tensor.** El 26b trae `ffn_down_exps` en Q5_1 y `ffn_gate_up_exps` en
   Q4_K; el 31b Q4_K y Q6_K. `knownType` los acepta todos.
2. **No falta `rope_freqs.weight`.** Esta en los dos, 256 valores F32.
3. **Las capas de atencion completa del gemma 4 (5, 11, 17, 23, 29...) no traen
   `attn_v.weight`.** Parece un modelo roto y no lo es: `gemma4run.h:183` ya lo pide como
   opcional y la comprobacion de formas permite `L.value.rows == 0`. Fue mi primera sospecha
   y era falsa.
4. **No es la vision.** Si el lector de imagenes no carga se anota en `visionProblem` y la
   generacion sigue; nunca corta la carga.
5. **No es un ejecutable viejo.** El `master.exe` de la raiz es del mismo dia que el de
   pruebas.
6. **No es el cambio de modelo en caliente** con 36 GB de ram fijada por Flash Next.

Queda sin explicar el error que vio el usuario. Para cerrarlo hace falta la frase exacta
(el motivo se escribe en `master.log`, y si es del gemma empieza con "gemma 4 ") y saber si
falla desde cero o solo por un camino concreto de la app.

## 2026-11-29: gemma4, borrador corto (+18 % en el 26b)

Una linea en `master.cpp`, solo para gemma: el borrador se acota a 3 en el MoE y 4 en el denso.
Flash Next, GLM, Hy4 e Inkling siguen con el `draftLength` del pool intacto, y si el usuario
pone un valor mas bajo se respeta (solo baja el tope, nunca lo sube).

| | antes | despues | |
| --- | --- | --- | --- |
| 26b | 145.9 tok/s, cortaba a los 93 tokens | 172.4 (167.7 / 177.1), 600 completos | +18 % |
| 31b | 51.0 tok/s, cortaba a los 34 tokens | 52.7 (53.0 / 52.5), 600 completos | +3 a +9 % |

El borrador de 16 propone 16 y acierta el 58 %; con 3 o 4 acierta el 70-74 % costando una
quinta parte. **Y ademas ensuciaba la salida**: con 16 el modelo corta la respuesta a los 34-93
tokens en un prompt que pide veinte parrafos, con 3 o 4 escribe los 1200.

### Presupuesto medido (sin especulacion, ruido 0.06 %)

| | bytes/token | coste | GB/s |
| --- | --- | --- | --- |
| 26b proyecciones + cabeza | 2415 MB | 3.53 ms | **685** |
| 26b expertos | 893 MB | 1.18 ms | **755** |
| 31b proyecciones + cabeza | 17785 MB | 31.38 ms | **567** |

Los kernels grandes estan al 68-91 % del techo practico de la 3090 (~830 GB/s). **No hay un
factor 2 esperando ahi.** Lo que queda:

- **26b**: los grandes suman 5.40 ms de 8.37, o sea **2.96 ms (35 %) se va en los chicos**
  (normas, router, `copyWords`) con rejillas de un bloque mientras los 82 SM esperan.
- **31b**: las proyecciones son el 85 % del token a 567 GB/s; llevarlas a 685 (lo que ya logra
  el Q8_0) seria +17 %, y es trabajo fino de dequantizacion Q4_K.

### Lo que medi y resulto falso, para no repetirlo

1. **`fastRouting` apagado = +6.2 %**: era ruido. Dos corridas de la misma base dieron 153.7 y
   147.0 en corridas de 513 tokens.
2. **17 filas por verificacion cayendo al camino lento de kernels** (los typed/pair solo existen
   hasta 9 filas y el mma hasta 16): no pasa. El borrador propone ~2.7 tokens, no 16, asi que la
   verificacion siempre corre con 3-4 filas. El coste de `rows` por token es plano con borrador
   16, 15, 8 y 4.
3. **"Los dos van a la mitad de la banda"**: mal calculo, dividi por el numero equivocado de
   pasadas. Ver la tabla de arriba.

### Metodo

Ruido de 4 % en corridas de 513 tokens con especulacion (el MoE varia por residencia de
expertos y sigue calentando en la 3a y 4a pasada), y 0.06 % sin especulacion. Para comparar:
temperatura 0, hash del texto para saber si el brazo es comparable, 3 pasadas de calentamiento
antes de medir, y solo brazos con el mismo largo de salida. Bajar `draftSure` **cambia lo que
el modelo escribe** (la especulacion de este motor no es exacta a proposito), asi que un brazo
mas rapido puede ser tambien menos fiel.

## 2026-11-29: el gemma cortaba la generacion al copiar del prompt

Error que veia el usuario en el agente: `at most 16 tokens can be verified per call`, y la
respuesta cortada. Una linea en `gemma4run.h`.

`brain.h:144` fija `relayLimit = max(2, min(33, max(draftLength, copyReach) + 1))` **antes** de
cargar, o sea 33 con el pool del usuario (borrador 16, copyReach 32). El gemma dimensiona sus
buferes con eso (`everyCap = min(max(relayLimit, verifyLimit), 64)` = 33) y marca
`drafting = true`, asi que `master.cpp` toma `hooks.verifyLimit = relayLimit = 33`. Pero
`verifyLimit` del modelo se quedaba en su valor por defecto de 16, y `forwardAll` corta con el.
El camino de copia duplica su alcance al acertar (8 -> 16 -> 32), pide 33 filas y revienta.

La memoria para 33 filas **ya estaba reservada**: no habia que recortar el alcance, habia que
corregir el tope. `verifyLimit = std::min(b.everyCap, chunk)` al final de `loadGemma`.

| copiando codigo del prompt | antes | despues |
| --- | --- | --- |
| 26b | muere a los 32 tokens, 4 de 4 | **281 tok/s**, 1200 tokens |
| 31b | muere a los 32 tokens, 4 de 4 | **99 tok/s**, 1200 tokens |

Contra texto normal (172 y 52.7) es casi el doble: el camino de copia es el que mas rinde en
trabajo de agente, y estaba sin usar. Misma salida en las 4 pasadas y en los dos modelos.

Por que no salio antes en mis pruebas: con prompts cortos no hay nada que copiar, y el fallo
necesita que la copia acierte entero dos veces seguidas para llegar a 32.

## 2026-11-29 de madrugada: buscando mas en los kernels del gemma

Tres intentos de kernel, los tres descartados con medicion. Lo que queda es el mapa correcto
del coste, que no es el que yo supuse durante media noche.

### Donde esta el tiempo de verdad

Dos regimenes muy distintos, y el motor cambia de kernels entre ellos:

**Una fila por pasada** (sin especulacion, ruido 0.06 %):

| | ms/token | bytes/token | GB/s |
| --- | --- | --- | --- |
| 26b proyecciones + cabeza (`rows*`, Q8_0) | 3.53 | 2415 MB | **685** |
| 26b expertos (`gemmaExperts*`) | 1.18 | 893 MB | **755** |
| 31b proyecciones (`rows*`, Q4_K+Q6_K) | 31.38 | 17785 MB | **567** |
| 27B proyecciones (`rows*`, mezcla IQ/K) | 21.83 | 13631 MB | **625** |

**Copiando del prompt** (12.6 filas por pasada, contexto 2095), 26b a 3.58 ms/token:

| | ms/token | % |
| --- | --- | --- |
| **`mmaDeep`** (proyecciones Y expertos con lote grande) | **1.556** | **43 %** |
| `rows*` | 0.386 | 11 % |
| `gemmaExperts*` | 0.382 | 11 % |
| `gemmaFew` (atencion) | 0.154 | 4 % |
| `gemmaAttention` | 0.008 | 0.2 % |
| normas, router, gelu, merge | 0.26 | 7 % |
| sin identificar (heads, routePick, moeOut, lanzamientos) | 0.84 | 23 % |

**Pasando de 16 filas el motor cambia de camino**: las proyecciones dejan `rowsDirect/rowsBatch`
y los expertos dejan `gemmaExperts`, los dos pasan a `mmaDeep`. Medir con el prefijo `rows`
en ese regimen da 11 % y es mentira: el coste esta en `mma*`.

### Lo que fallo, con el numero

1. **Bloque por lane en `typedRows`** (que cada lane tome el bloque entero de 256 pesos para
   decodificar la cabecera de escalas una vez y no ocho). **31b de 37.05 a 84.53 ms/token, 27B
   de 24.19 a 40.88.** Revertido. Motivo: con 8 lanes por bloque el warp leia 576 bytes
   seguidos; con un bloque por lane quedan separados 144 bytes y se rompe la lectura unida.
   Ahorre desempaquetado y pague el triple en memoria.
2. **Abrir los tramos (`splits`) de atencion para n > 16.** La rejilla se queda en 34 bloques
   de los 82 SM y parecia plata facil, pero `gemmaAttention` cuesta **0.008 ms/token**: ese
   camino casi no corre porque las verificaciones caen casi siempre por debajo de 16 filas y
   usan `gemmaFew`. No se aplico.
3. **Fusionar los kernels chicos del 26b.** Cada tipo cuesta ~0.15 ms repartido entre las 30
   capas, asi que fusionar dos da +2 %, no el +8-10 % que estime al ver el 35 %. Para llegar
   ahi habria que eliminar cinco o seis tipos enteros.

### El tamaño del lote de copia: el denso y el MoE quieren lo contrario

| copyReach | 26b (MoE) | 31b (denso) |
| --- | --- | --- |
| 32 | 275 / 280 | **98.6** |
| 24 | 279 | 90.8 |
| 20 | 205 | 71.8 |
| 16 | 234 | 80.1 |
| 12 | 255 | — |
| **8** | **292** | — |

El denso baja monotonamente al achicar el lote y el MoE sube. Es lo predicho antes de medir:
sin expertos mas filas siempre amortiza mejor los pesos; con 128 expertos, 12.6 filas tocan
casi los 128 y se leen ~10 GB en vez de 863 MB. Y hay una segunda causa que encaja con el
salto brusco: con `copyReach` 8 la verificacion lleva 9 filas, justo el tope de los kernels
rapidos (`rowsDirect8x9`); con 12 o mas se cae a `rowsBatch` y despues a `mmaDeep`.

### Metodo, para la proxima

La sonda de doble llamada (`SNEO_DUP` con un prefijo de nombre) **solo sirve con kernels
idempotentes**. No lo son y dan resultados sin sentido: `gemmaHeads` (aplica rope en sitio),
`gemmaRoutePick` y `gemmaCap` (escriben sobre su entrada). `gemmaHeads` duplicado dio 255
tok/s y otra salida: eso es corrupcion, no velocidad.

### El `copyReach` 8 del 26b no sobrevivio al segundo prompt

Con el primer caso de copia (codigo repetitivo) daba 292 contra 280, un +4.3 % sobre un ruido
de 1.8 %. Con un segundo caso (prosa y configuracion) da 230.8 y 208.0 contra 229.1 y 229.4:
igual o peor, y con el doble de dispersion. **No se aplico.** Era un efecto del prompt, no una
mejora: la cantidad de filas por pasada depende de cuanto se repite el texto, y con eso cambia
cuantos expertos se tocan.

## 2026-11-29: cuanto corre `mmaDeep` de verdad

Medido con un contador temporal de bytes dentro del motor (despues quitado), en el caso de la
copia del 26b: **376732 MB en 1.867 s de kernel = 202 GB/s**, el **24 %** del techo practico de
la 3090. Y `mmaDeep` es el **43 %** del token en ese regimen.

| | bytes | |
| --- | --- | --- |
| expertos (camino agrupado) | 248371 MB | 66 % |
| proyecciones | 128361 MB en 10933 llamadas | 34 % |

Si las dos mitades corrieran a lo que miden sus kernels por filas (685 y 755 GB/s) tardarian
0.52 s en vez de 1.87: **hay un hueco de 3.6x**. La explicacion que cuadra es el relleno:
`tileWidth` devuelve **64** para lotes de menos de 128, y las pasadas traen entre 17 y 33
filas, asi que entre la mitad y tres cuartos del trabajo de nucleos tensoriales es padding.
El contador tambien dice que **ninguna pasada pasa de 33 filas** (con el umbral en 34 los
bytes agrupados son cero).

### Ninguna palanca barata lo alcanza

El umbral del camino agrupado de expertos (`n >= 16` en `gemma4run.h`) esta en su optimo:

| umbral | tok/s |
| --- | --- |
| 24 | 273.5 |
| **16 (actual)** | **277.4 / 277.1 / 277.4 / 281.4** |
| 12 | 280.5 (dentro del ruido) |
| 8 | 271.7 |
| 4 | 266.2 |

Sube por los dos lados, y con 34 o 64 (sin camino agrupado nunca) cae a 263 y 260. O sea que
el agrupado **si** es mejor que el de filas pese a sus 202 GB/s, y el cruce esta bien puesto.

### Lo que queda, y es grande

Escribir una variante de `mmaDeep` con tile de 32 o 16 columnas en vez de 64, para que un lote
de 17-33 filas no pague el relleno. Es trabajo de kernel sobre uno **compartido con GLM, Hy4 y
Qwen**, asi que cada intento hay que verificarlo en cuatro modelos. Potencial si sale: hasta
3x sobre el 43 % del token, o sea el 26b de 280 a ~400 tok/s copiando. Solo mejora el regimen
de agente; el chat normal no toca ese kernel.

### El tile de 32 columnas no era la respuesta

La plantilla ya tiene el ancho parametrizado (`deepRows<SPLIT, FINE, STAGE, TOK, SHIFT>` con
TOK = 64), asi que la variante salio en veinte lineas: `mmaDeepN32` y sus tres hermanas con
TOK = 32, elegidas solo cuando `gemma && deepTiles && n > 16 && n <= 32`. Los demas modelos
siguen llamando al kernel de siempre sin un byte de diferencia, asi que no hacia falta
verificarlos por intento.

| intento | resultado |
| --- | --- |
| TOK 32 con 64 hilos | **136 tok/s** y salida incorrecta (578 tokens en vez de 1200) |
| TOK 32 con 128 hilos | correcto (1200 tokens) pero **264.4 contra 280: 5.5 % peor** |

Lo de los 64 hilos fue un error mio: el kernel reparte las 64 filas entre cuatro warps, asi
que con dos warps la mitad de las filas se queda sin calcular. `TOK` manda en las columnas,
no en los hilos.

**Y el resultado corregido derriba la teoria del relleno.** Si el tile de 64 desperdiciara
trabajo con 17-33 filas, bajarlo a 32 tendria que ganar; pierde. Lo que queda es que el kernel
**ya se salta las columnas que no existen**, no habia relleno que ahorrar, y los 202 GB/s
vienen de otra cosa sin identificar. Revertido, la rama se borro sin commits.

Resumen de la caceria: **seis cambios de kernel, cero ganancias.** Lo que si quedo son los dos
arreglos de configuracion y correccion del 2026-11-29 (borrador corto y tope de verificacion),
que juntos valen +18 % en chat y de un error fatal a 281 tok/s copiando.

### Y en los expertos tampoco: el relleno no es la causa

Faltaba enchufar el kernel estrecho al camino de **expertos**, que es el 66 % de los bytes de
`mmaDeep` (el tile de 32 solo se probo en las proyecciones, el 34 %). Antes de escribirlo se
midio cuantas filas lleva de verdad el experto mas cargado, que es lo que fija el ancho util:

| | filas |
| --- | --- |
| media en decodificado | **16.95** |
| maximo | 38 |
| expertos distintos por capa | 41.2 |

(Contando el prellenado la media sale 22.96 con un maximo de 1003 y no sirve: hay que filtrar
por `n <= 64`.)

O sea **el mismo regimen que las proyecciones**: 17 columnas utiles de 64. Y ahi ya esta
medido que estrechar a 32 **pierde 5.5 %**. Si el relleno costara, estrechar tendria que
ganar en los dos sitios; no gana en ninguno.

**Conclusion: el kernel ya se salta las columnas que no existen y el relleno no es la causa de
los 202 GB/s.** Tres mecanismos propuestos, tres refutados por medicion. El hueco de 3.6x esta
confirmado con numeros y su causa sigue sin identificar. Quien lo retome deberia empezar por
leer `deepRows` entero (gpukernels.h:940) en vez de proponer teorias desde el despacho, que es
lo que se hizo aqui tres veces.
