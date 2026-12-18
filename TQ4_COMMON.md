# TQ4 common layer: shared format/codec/kernels/IRON TQ mode

> Статус: завершено (Phase 1–4). Phase 1 `000c0a9b` (host), Phase 2
> `d0d3ee68` (AIE kernels), Phase 3 `3e030ce2` (IRON TQ mode); Phase 4 —
> финальные гейты, этот документ и Session 17 в `TQ4_HANDOFF.md`.

Цель — один переиспользуемый TQ4/plane4-слой для разных моделей и геометрий
(стандартные и гибридные GDN+Attention GQA/MHA-модели, включая
`qwen4_moe_npu`), без изменения поведения Qwen3.8, формата plane4, байтовой
раскладки, RTP-адресов, lock-станз и существующих флагов.

## 1. Что общего, а что модельно-специфично

### Host: `FLM_DLL/include/tq4/`

| Файл | Содержимое | Модельно-независимое? |
|---|---|---|
| `tq4/tq4.hpp` | bf16-точная 16-уровневая Lloyd-Max таблица `CB`/`CODEBOOK`, `SEED = 0x1234`, `lcg`, `wht`, `signs`, `to_domain`/`from_domain`, `nearest`, `pack`/`unpack` (head_dim параметр вызова, стек до `MAX_DIM = 1024`), 16-битный RMS-квантайзер `rms_to_q16`/`q16_to_rms` (+ алиасы `rms_to_q`/`q_to_rms`, шаг `16/65535`), `load_rms16`/`store_rms16`, bf16 bit-конвертеры, `kv_layer_idx`/`kv_layer_idx_of` | да |
| `tq4/tq4_plane4.hpp` | `plane4_layout<DH, KV_HEADS, KEYS_PER_CHUNK=16, HEADS_PER_COL=2>` (и алиас `plane4_format`): размеры кодов/RMS слотов/чанков/групп, `NUM_COLS = KV_HEADS / 2`, `build(MAX_L)` с требованием `MAX_L % 16 == 0`, адресация `k_chunk_at/v_chunk_at/k_rms_chunk_at/v_rms_chunk_at/k_code_at/v_code_at/k_rms_at/v_rms_at`, pack/unpack строк и плоскостей, bf16-staging `pack_plane_bf16`, `pack_plane_v_bf16`, `unpack_plane_bf16`, `unpack_plane_v_bf16` с sub-range `t0/n` | да |
| `detail/qwen3_8mtp_npu/verify/npu/tq4.hpp` | тонкий адаптер: `DIM = 256`, реэкспорт общего ядра, Qwen3.8-флаги `FLM_TQ4`, `FLM_TQ4_VERIFY`, `FLM_TQ4_PREFILL_BF16`, `FLM_TQ4_PLANE4`, `FLM_PLANE4_DUMP` | Qwen3.8 |
| `detail/qwen3_8mtp_npu/verify/npu/tq4_plane4.hpp` | адаптер `plane4_layout<256, 4>` + имена/константы `PLANE4_*`, обёртки `pack_row_k4`/`pack_row_v4`/`unpack_row4<256>` | Qwen3.8 |
| `detail/qwen3_8mtp_npu/verify/npu/tq4_plane.hpp` | legacy V4-кодек: 16-битный слот `[12-bit rms][4-bit code]` (4096 B/key); остаётся отдельным кодеком Qwen3.8, `FLM_TQ4_PLANE4=0` не ломается | Qwen3.8 (legacy кодек) |

`tq4_cb`/`tq4_seed` в `attn_layer.hpp` ссылаются на общие `CB`/`SEED`.

### Геометрии plane4 (проверено host-тестом)

| Геометрия | Колонок (`kv_heads/2`) | Код/голова | Chunk (codes+rms) | Group | B/key/плоскость | B/key K+V |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.8 `head_dim=256, kv_heads=4` | 2 | 128 B | `4096+128 = 4224` | 8448 | 528 | **1056** |
| Qwen4 `head_dim=256, kv_heads=2` | 1 | 128 B | `4096+128 = 4224` | 4224 | 264 | **528** |
| синтетика `head_dim=128, kv_heads=2` | 1 | 64 B | `2048+128 = 2176` | 2176 | 136 | **272** |
| синтетика `head_dim=128, kv_heads=4` | 2 | 64 B | `2048+128 = 2176` | 4352 | 272 | **544** |

Формат чанка: `[keys16][heads_per_col=2][head_dim/2 B codes]` + RMS
`[head][key16] u32-слот (u16 в младшей половине)`; низкий nibble = чётная
размерность; RMS `u16 = round(rms / (16/65535))`; кодбук — bf16-точная
Lloyd-Max `CB4`, WHT/seed `0x1234`. Чанк/группа/кодовая строка выровнены на
64 B, RMS-слоты — на 4 B (word-aligned DMA).

### Индексация слоёв

Общие хелперы состояния/снапшотов должны индексировать KV-кэш по **индексу
KV/attention-слоя** (`kv_layer_idx`), а не по сквозному номеру слоя модели:
- Qwen3.8: 64 слоя, `full_attention_interval = 4`, attention-слои
  `il % 4 == 3` → `kv_layer_idx = il / 4` = `0..15`;
- Qwen4: 40 слоёв, `il % 4 == 3` → `kv_layer_idx = il / 4` = `0..9`
  (`a = il / 4` в `qwen4_moe_npu`).
Публичный ABI `hybrid_engine_state` Qwen3.8 (`state`/`kv_k`/`kv_v`,
`kv_format`/`kv_source`) не меняется; общие хелперы (`tq4.hpp`,
`kv_layer_idx`, `kv_layer_idx_of`) дают единое правило для новых моделей.

### Ядра (AIE/Peano)

Общий заголовок `FLM_Xclbin/common/kernel/tq4_aie_common.h`
(namespace `flm::tq4`; включается адаптером после `flm_rsqrt.h`) задаёт
`geometry<DH, KEYS=16, DB=8, L_ROWS=8, RMS_SLOT_BYTES=4, ROTARY_DIM=DH>` и
`rope_geometry<DH, ROTARY_DIM, VEC>`. Параметры: `DH` (`256/128/64…`),
`KEYS=16`, `DB=8`, `L_ROWS=8` (`L_TOKENS`), RMS-слот 4 B, `ROTARY_DIM`
(частичный RoPE: вращается префикс `[0, ROTARY_DIM)`, а WHT домена кодбука
всегда идёт по полному `DH`; у Qwen3.8 `DH=256, ROTARY_DIM=64`, полный
RoPE — `ROTARY_DIM=DH`). Общие части: LUT init/dequant (`init_lut`,
`dequant_slots_lut/v`, `slot_rms16`), `expand_codes`/`expand_codes_v`,
`rms16_plane4`, packer'ы `pack_row_*` / `pack_row_plane4` (+ K/V),
`from_domain_rows`, `rotate_row_f32`, кодбук `CB4_BITS`, `nearest_code`,
helper'ы rms-on-scores/probs `scale_scores_by_rms` / `scale_probs_by_rms`.

Qwen3.8 `kernels/tq4_aie.h` — тонкий адаптер (`geom = geometry<256,16,8,8,4>`,
таблица кодовбука с `static_assert` против общей, статические `.bss`
scratch-буферы, прежние имена/сигнатуры/атрибуты); emitted-функции оформлены
макросами `FLM_TQ4_*`, раскрываемыми в адаптере, чтобы шаблоны имели один
источник истины при byte-exact `.o`. `attn_qk.cc`/`attn_kv.cc` вызывают
общие rms-хуки, не меняя mmul-циклы; `rope.cc` использует `rope_geometry`
для частичного RoPE и `geom` для plane4 pass-буфера. `gated_attention_prefill/
kernel/tq4_aie.h` синхронизирован по общим частям (prefill-only 12-bit K /
5-bit V slot-декванты сохранены). В `makefiles/kernel.mk` обоих юнитов
добавлен `-I .../common/kernel` и зависимость от общих заголовков.

Сохраняются: `noinline`/stack-бюджеты (1 KB stack, статические `.bss`
буферы), LUT-пары в банках `0/3`, guard `TQ4_KV || PLANE4_KV` для поворота
`q`, `ATTN_G == 1`, `#error` для Chess (`__chess__`) под TQ4/plane4.
Phase 2 гейт: 21/21 `.o` md5 (base/TQ4/plane4) совпали с baseline; RTP-гейты
`57344/36864`, `57408/36864`, `43008/20768`; plane4 `layer.xclbin` 475434 B;
prefill kernel собирается; альтернативная геометрия `DH=128/64`,
`ROTARY_DIM=32` компилируется.

### IRON TQ mode

Общий Python-модуль `FLM_Xclbin/common/iron/tq4.py`:

- **Режим:** `TQMode` (`base`/`v4`/`plane4`, свойства `is_tq`/`is_plane4`),
  `env_flag`, `tq_mode_from_env(attn_g, env)` (приоритет `plane4 > TQ4 >
  base`), `require_attn_g1` (`ValueError` для TQ/plane4 при `ATTN_G != 1`).
- **Геометрия:** `TQGeometry(head_dim, kv_heads, keys_per_chunk=16,
  heads_per_col=2, rms_slot_bytes=4, l_tokens=8, pack_src_heads=None)`:
  `num_cols = kv_heads // 2`, `chunk_{code,rms,}_bytes`, `group_bytes`,
  `key_bytes`, `layer_key_bytes`, `cu_{code,rms,}_bytes`,
  `scratch_elems/bytes`, `rope_*` (префикс bf16-строк + `num_cols` блоков
  codes+rms: Qwen3.8 `6272 = 2048 + 4224`, Qwen4 `3136 = 1024 + 2112`),
  `rope_column_{code,rms}_offset`, `chunk_regions()`, `cu_regions()`,
  `code_dma_order()`, `summary()`, `self_check()` (256x4, 256x2, 128x4,
  128x2).
- **Packed tile-типы и буферы:** `packed_code_ty`, `packed_rms_ty`,
  `packed_scratch_ty`, `qk_lut_ty`, `kv_lut_ty`; `LUT_BANKS=(0,3)`,
  `set_mem_bank`, `alloc_lut_pair`, `alloc_ct_plane_buffers`,
  `alloc_memtile_chunk_buffers` (порядок объявления сохраняется).
- **Дескрипторы и локи:** `PackedRegions`, `BD_DIM_MAX_10BIT=1023`,
  `fits_10bit`, `split_run`, `assert_word_aligned`; `LockPair`,
  `LockChain`, `QK_/KV_{CODE,RMS}_LOCKS`, `MT_{K,V}_{CODE,RMS}_LOCKS`,
  `MT_O_LOCKS`.

Qwen3.8 `iron/{constants.py,attn.py,RoPE.py,layer_aie.py}` используют общий
модуль: `constants.py` добавляет `common/iron` в `sys.path` и строит
`TQ_MODE`, `attn.py`/`RoPE.py` берут `TQGeometry`, типы, фабрики буферов,
LUT-банки и цепочки локов, `layer_aie.py` выводит attention-колонки из
`num_cols` (Qwen3.8 остаётся 2 колонки × 2 CU). Граф/топология и модель —
Qwen3.8-специфичны. Phase 3 гейт: `layer.mlir`, `input_with_addresses.mlir`,
`rtp_addresses.txt` и карта buffer→address/bank **byte-identical** baseline
для base/TQ4/plane4 (253/269/301 буферов); RTP `57344/36864`, `57408/36864`,
`43008/20768`; plane4 xclbin 475434 B; geometry self-check 70/70 (включая
Qwen4 `256x2` = 528 B/key); lock-станзы и
`src/xclbins/Qwen3.8-27B-NPU2/attention_layer_plane4.xclbin` не менялись.

### Модельно-специфичное Qwen3.8

Флаги `FLM_TQ4*`, имена xclbin/слотов (`attention_layer.xclbin`,
`attention_layer_plane4.xclbin`, `attention_prefill.xclbin`), RTP-слоты и
`attn_rtp_addresses::plane4()`, `attn_layer.hpp`/`attn_sequence.*`/
`layer_stack.hpp`, bf16-staging BO и его ленивое освобождение (P0),
`set_max_length`/`plane_rows_`, `write_rows` sync/bounds, snapshots
bf16-ABI с тегами `kv_format`/`kv_source` (`BF16`/`V4`/`P4`), V4 legacy
кодек, `FLM_Q38_PLANE4_RTP` (только debug override), `FLM_PLANE4_DUMP*`,
`ATTN_G=1` guard в `aie_array_layout.h`/`constants.py`.

## 2. Как добавить TQ к новой модели (чек-лист)

1. **Геометрия формата.** Определить `head_dim`, `kv_heads`,
   `keys_per_chunk=16`, `heads_per_col=2`, `ROTARY_DIM` (полный или
   частичный RoPE), `MAX_L` (кратно 16 и `PREFILL_CHUNK`, если есть
   prefill-раскладка). Создать адаптер `plane4_layout<head_dim, kv_heads>`;
   для `kv_heads=2` это 1 колонка и 528 B/key K+V при `head_dim=256`.
2. **Kernel-хуки.** Подключить общий `common/kernel/tq4_aie_common.h` через
   свой `kernels/tq4_aie.h`; задать `geometry<DH,16,8,8,4,ROTARY_DIM>` и
   `rope_geometry<DH,ROTARY_DIM,VEC>`; сохранить LUT-банки 0/3,
   `noinline`/stack-бюджеты, `ATTN_G==1`, Chess `#error`. В `attn_qk`
   вставить `scale_scores_by_rms`, в `attn_kv` — `scale_probs_by_rms`; в
   `rope.cc` — guard поворота `q` под `TQ4_KV || PLANE4_KV` и упаковку
   строк plane4 через общий helper. MMUL-циклы модели не менять.
3. **IRON TQ mode.** Описать модель/топологию в своём `iron/models/*.py` и
   графе (`layer_aie.py`), используя `common/iron/tq4.py`: режим по
   `TQ4_KV`/`PLANE4_KV`, `num_cols = kv_heads // 2`, packed tile-типы,
   rms-буферы/BD, LUT-буферы `mem_bank` 0/3, split `4096+128`, 16-key
   чанки, word-aligned runs, кредитные цепочки; проверить `ATTN_G == 1`.
4. **Sequence/descriptors с учётом `kv_layer_idx`.** В sequence-генераторе
   использовать адресацию `plane4_layout` (chunk/group/row/rms) и
   индексацию KV-слоёв через `kv_layer_idx` (не сквозной индекс слоёв
   модели); ragged append — два BD при пересечении 16-key группы; replay —
   два 2112-B (для 256-dim) run'а на чанк; проверить лимиты 10-битных
   dims/BD id.
5. **Engine cache/staging/snapshots.** Держать bf16 staging BO для
   prefill/base-пути и лениво создавать/освобождать его после `to_packed`;
   `set_max_length` хранит собственный `plane_rows_`; snapshots оставить
   bf16-ABI с тегами `kv_format`/`kv_source` (добавить свой тег формата,
   если он отличается от `BF16`/`V4`/`P4`); `write_rows` синхронизирует
   device и проверяет bounds.
6. **RTP slot / xclbin / lock.** Для TQ-сборки завести отдельный
   build-unit/slot (или переиспользовать существующий, если модель
   делит ядро), добавить RTP-ожидание в `bitstream.mk`, станзу в
   `rtp_addresses.lock.txt`, записи в `kernel_assignment.json/.md`,
   `build_units.json`, `engines.json` (и продукт через devkit-swap flow).
   Не менять lock/адреса чужих слотов; сверять `rtp_addresses.txt`.
7. **Тесты.** Host-тест геометрии (layout/golden/round-trip/sub-range/
   sentinel для `head_dim/kv_heads`), компиляция ядер под `DH`/`ROTARY_DIM`
   (включая альтернативную геометрию), byte-exact `.o` для существующих
   сборок, `bitstream.mk` RTP-гейт, `devkit_check.py`/`test_devkit_*`,
   сборка engine, затем NPU-гейты (короткие ответы, exact-md5, verify
   ms/row, grow/MAX_L, split >16k/prefix save-resume).

## 3. Заметка по `qwen4_moe_npu`

- 40 слоёв, full-attention при `il % 4 == 3` → **10 attention-слоёв**;
  индекс KV-кэша `a = il / 4` (`0..9`). GDN-слои (30 шт.) хранят
  рекуррентное состояние отдельно, по сквозному `il`.
- Голова: `NH=16`, `NKV=2`, `DH=256`; `ROPE_DIMS=64`
  (`partial_rotary_factor=0.25`, M-RoPE sections `{11,11,10}`);
  гейтованное attention.
- Для plane4: `kv_heads=2` → **одна колонка**, chunk = group = 4224 B,
  `264 B/key/plane`, **528 B/key K+V**; `head_dim=256`, частичный RoPE 64.
- **Важно для портирования:** в текущем дереве attention-core Qwen4
  исполняется на хосте (`qwen4_moe_forward.cpp:attn_block`, строка ~1407,
  `a = il / 4`), а NPU-слоты `qwen4:35b-a3b` — это только проекции/MoE:
  `decode.xclbin`, `prefill_overlay.xclbin`, `verify.xclbin`
  (`xclbins-Qwen4_decode_layer` / `xclbins-Qwen4_prefill_overlay` /
  `xclbins-Qwen4_verify_layer`). Отдельного attention-xclbin и RTP-пары
  attention у Qwen4 сейчас нет.
- `attn_bfp16c.xclbin` не является kernel'ом Qwen4: в дереве он относится
  к `xclbins-Qwen3_5_gated_attention_prefill_chunked` (Qwen3.5/MiniCPM_V,
  8 q heads / 2 kv heads × 256). При будущем портировании TQ на Qwen4
  нужно либо добавить attention-путь/ядро и его слот, либо адаптировать
  host-attention; ссылка на `attn_bfp16c.xclbin` из постановки —
  ориентир по геометрии/соседнему юниту, а не фактический слот Qwen4.
- Qwen4 использует собственный `saved_context` (без тегов
  `kv_format`/`kv_source` и без `hybrid_engine_state`), поэтому при
  портировании теги формата надо добавить и ему.
- TQ на `qwen4_moe_npu` в этой задаче **не портирован**; готовность
  доказана host-тестом геометрии `256x2` и шаблонами ядер/IRON.

## 4. Известные ограничения

- **MLA / латентный KV** не поддерживается: формат хранит коды по
  `head_dim` на KV-голову; латентный общий KV требует отдельной проекции
  и другой раскладки (вне общего plane4-слоя).
- **Sliding-only attention** (модели только со скользящим окном без
  полного attention-кэша) не покрыты: plane4/sequence рассчитаны на
  полноразмерный KV-кэш и replay/чанки; окно потребовало бы ring-буфера
  или отдельной маски/адресации.
- **Device-only кэш**: snapshots/prefix-cache остаются dense bf16 ABI;
  4-битные on-disk snapshots не вводились (тег `kv_format` защищает от
  чтения чужого формата).
- **V4 legacy** (16-битный слот) сохранён только для Qwen3.8 и не является
  общим кодеком для новых моделей.
- **Partial RoPE**: поддержан параметром `ROTARY_DIM`; полный WHT домена
  кодбука остаётся размерности `DH`, частичная ротация применяется до
  упаковки в `rope.cc`.
- **ATTN_G > 1 / Chess**: TQ4/plane4 требуют Peano и `ATTN_G == 1`;
  Chess-ветка без V-rms закрыта `#error`.

## 5. Финальные гейты (Phase 4)

| Гейт | Результат | Лог |
|---|---|---|
| `tq4_plane4_test` (M2) | `PASS`: Qwen3.8 `256x4` + `256x2` + `128x2` + `128x4` (golden/адресация/round-trip/sentinel/sub-range), `kv_layer_idx` Qwen3.8 0..15 / Qwen4 0..9 | `/tmp/opencode/final_host_test.log` |
| `devkit_check.py` / `test_devkit_*.py` | `ok` / `357 tests OK` | `/tmp/opencode/final_devkit_check.log`, `/tmp/opencode/final_test_devkit.log` |
| Engine clean build (`FLM_USE_HRX=1 make clean && make -j8 CXX=g++-15`) | ok, `libqwen3_8mtp_npu.so` md5 `9af5a2dd4660d048c11382be21ce0a5e` | `/tmp/opencode/final_engine_build.log` |
| Kernel `.o` md5 | 21/21 равны pre-refactor baseline (base/TQ4/plane4) | `/tmp/opencode/phase2_md5_table.txt` |
| Bitstream RTP gates | base `57344/36864`, TQ4 `57408/36864`, plane4 `43008/20768`; `rtp_addresses.txt` md5 `b68d5d6f…`; plane4 xclbin 475434 B; MLIR/адресные карты byte-identical baseline | `/tmp/opencode/phase3_*`, `/tmp/opencode/final_bitstream_*.log` |
| NPU plane4 (`FLM_TQ4_PLANE4=1`) | RTP `43008/20768`; `391`; BANANA `2 + 2 is 4.`+`BANANA`; Paris; exact-512 `0e6395ad…`; exact-1542 `14501c87…`; verify 128–205 ms/row | `/tmp/opencode/final_plane4_gate.log`, `/tmp/opencode/final_plane4_server.log` |
| NPU V4 (`FLM_TQ4_PLANE4=0`) | RTP `57408/36864`; `391`; BANANA `2 + 2 = 4.`+`BANANA`; Paris; те же md5; verify 130–195 ms/row | `/tmp/opencode/final_v4_gate.log` |
| NPU base (`FLM_TQ4=0`) | RTP `57344/36864`; `391`; BANANA; Paris; те же md5; verify 99–124 ms/row | `/tmp/opencode/final_base_gate.log` |
| NPU grow (`-c 512` → `/set ctx-len 12288`) | plane4 и V4: `Context grown to 16384...`, `391` → `391` | `/tmp/opencode/final_grow_all.log`, `final_{plane4,v4}_grow.log` |
| Гигиена | один NPU-инстанс, после каждого прогона процессов нет; `FLM_Q38_PLANE4_RTP` не задавался; `rtp_addresses.lock.txt` / `src/xclbins/` не менялись | — |
