"""Build the optional exact-order Step5 owner add/norm/INT8 kernel."""
import argparse
import os
from pathlib import Path
import torch
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output-dir',type=Path,required=True)
args=parser.parse_args()
work=args.output_dir.expanduser().resolve()
work.mkdir(parents=True,exist_ok=True)
os.environ['AITER_JIT_DIR']=str(work/'jit')
if 'GPU_ARCHS' not in os.environ:
    os.environ['GPU_ARCHS']=torch.cuda.get_device_properties(0).gcnArchName.split(':')[0]
os.environ.setdefault('MAX_JOBS','2')
from aiter.jit import core
core.build_module(md_name='step5_owner_add_norm_vector',
    srcs=[str((Path(__file__).resolve().parents[4] / 'csrc' / 'step5_owner_add_norm_kernel.cu'))],
    flags_extra_cc=[],flags_extra_hip=['-fno-fast-math','-ffp-contract=off'],
    blob_gen_cmd='',extra_include=[],extra_ldflags=[],verbose=True,
    is_python_module=True,is_standalone=False,torch_exclude=True)
print('STEP5_OWNER_ADD_NORM_NATIVE_MODULE='+str(work/'jit/step5_owner_add_norm_vector.so'),flush=True)
