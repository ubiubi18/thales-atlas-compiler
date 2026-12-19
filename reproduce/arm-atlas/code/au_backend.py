"""Add an opt-in Q5_K vocabulary callback to an isolated copy of the AL backend."""
import hashlib
from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).with_name('batch_backend.py')))
file = Path('al-src/ggml/src/ggml-cpu/ggml-cpu.c')
text = file.read_text()
decl = """
// Single owner, installed between completed decodes. Only for the tied Qwen3 head.
static atlas_chunk_t atlas_head = NULL;
GGML_BACKEND_API void atlas_set_head(atlas_chunk_t fn);
void atlas_set_head(atlas_chunk_t fn) { atlas_head = fn; }
"""
hook = """
    if (atlas_head && type == GGML_TYPE_Q5_K && dst->type == GGML_TYPE_F32 &&
        vec_dot_type == GGML_TYPE_Q8_K && num_rows_per_vec_dot == 1 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ne00 == ne10 && ne00 == 1024 && ne0 == ne01 && ne0 == 151936 &&
        nb01 == 704 && row_size == 1168 && src1_col_stride == row_size &&
        nb0 == 4 && nb1 == (size_t) ne0 * 4 &&
        ne1 <= 256 && ir0_end <= ne0 && ir1_end <= ne1 && !params->use_ref) {
        atlas_head(src0->data, wdata, dst->data, (int) ne00, (int) ne0, (int) ir0_start,
                   (int) ir0_end, (int) ir1_start, (int) ir1_end);
        return;
    }
"""
marker = 'static void ggml_compute_forward_mul_mat_one_chunk('
where = '    if (atlas_hook && type == GGML_TYPE_IQ4_XS'
if not __debug__:
    raise SystemExit('use ordinary Python with assertions enabled')
if decl in text:
    assert hook in text
else:
    assert hashlib.sha256(text.encode()).hexdigest() == '94593dd845b358fd09d49561252c3737e1d49d8b7755197e0413444f74ce5183'
    assert text.count(marker) == text.count(where) == 1
    file.write_text(text.replace(marker, decl + marker).replace(where, hook + where))
