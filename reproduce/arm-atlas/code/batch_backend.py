"""Add an optional chunk hook to a private, matching ggml source copy."""
import hashlib
from pathlib import Path
src=Path('al-src/ggml/src/ggml-cpu/ggml-cpu.c')
s=src.read_text()
prefix="""
// Local ARM benchmark. Change between completed decodes, with only one owner.
typedef void (*atlas_chunk_t)(const void *,const void *,void *,int,int,int,int,int,int);
static atlas_chunk_t atlas_hook = NULL;
GGML_BACKEND_API void atlas_set_chunk(atlas_chunk_t fn);
void atlas_set_chunk(atlas_chunk_t fn) { atlas_hook = fn; }
"""
hook="""
    if (atlas_hook && type == GGML_TYPE_IQ4_XS && dst->type == GGML_TYPE_F32 &&
        vec_dot_type == GGML_TYPE_Q8_K && num_rows_per_vec_dot == 1 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        ne00 == ne10 && ne00 % 256 == 0 && (ne00 == 1024 || ne00 == 3072) &&
        nb01 == (size_t) (ne00 / 256) * 136 && row_size == (size_t) (ne10 / 256) * 292 &&
        src1_col_stride == row_size && nb0 == 4 && nb1 == (size_t) ne0 * 4 &&
        ne0 == ne01 && ne0 <= 4096 && ne1 <= 256 && ir0_end <= ne0 && ir1_end <= ne1 &&
        !params->use_ref) {
        atlas_hook(src0->data, wdata, dst->data, (int) ne00, (int) ne0, (int) ir0_start,
                   (int) ir0_end, (int) ir1_start, (int) ir1_end);
        return;
    }
"""
marker="static void ggml_compute_forward_mul_mat_one_chunk("
where="    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;"
if prefix not in s:
    assert hashlib.sha256(s.encode()).hexdigest()=="8917010135e312504f834b590e324f79edd5ebdcafe1db761a022841c4e310e0"
    assert marker in s and where in s
    s=s.replace(marker,prefix+marker,1).replace(where,where+'\n'+hook,1)
    src.write_text(s)
else:
    assert hook in s
