"""
Hunyuan3D-2GP DirectML & Low-VRAM Hardware Interception Patch
Author: DTGillespie (github.com/DTGillespie)
Date: June 2026

Description:
    This patch executes low-level patching on the PyTorch execution stack 
    to trick NVIDIA-centric CUDA libraries (and VRAM managers like MMGP) into 
    routing compute through the Microsoft DirectML adapter backend. Additionally, 
    it injects an automatic, configurable host-side fallback mechanism for high-order 
    O(N^2) multi-head attention operations when VRAM limits overflow.
"""

import sys
import inspect
import torch
import torch_directml
import builtins as builtins_mod
import numpy as np
import tempfile
import os
import gc

fallback_mode = "native"
if "--attn-mode" in sys.argv:
    try:
        idx = sys.argv.index("--attn-mode")
        if idx + 1 < len(sys.argv):
            mode_val = sys.argv[idx + 1].strip().lower()
            if mode_val == "disk":
                fallback_mode = "disk"
    except ValueError:
        pass

# ==============================================================================
# SECTION 1: INSPECT VALIDATION GATE INTERCEPTION (TORCH._DYNAMO & JIT TRICKERY)
# ==============================================================================
_old_isclass = inspect.isclass
def _new_isclass(object):
    if hasattr(object, '__name__') and object.__name__ == 'DummyStream':
        return True
    return _old_isclass(object)
inspect.isclass = _new_isclass

_old_issubclass = issubclass
def _new_issubclass(cls, classinfo):
    if hasattr(cls, '__name__') and cls.__name__ == 'DummyStream':
        return True
    try:
        return _old_issubclass(cls, classinfo)
    except TypeError:
        return False
        
setattr(builtins_mod, 'issubclass', _new_issubclass)

if not hasattr(torch.nn, 'Buffer'):
    torch.nn.Buffer = torch.Tensor

# ==============================================================================
# SECTION 2: CUDA HARDWARE ABSTRACT LAYER (HAL) EMULATION
# ==============================================================================
torch.cuda.is_available = lambda: True
torch.cuda.device_count = lambda: 1
torch.cuda.set_device = lambda device: None
torch.cuda.get_device_name = lambda device=None: "DirectML AMD Adapter"
torch.cuda.current_device = lambda: 0
torch.cuda._lazy_init = lambda: None
torch.cuda.synchronize = lambda device=None: None
torch.cuda._exchange_device = lambda device: 0

class DummyDeviceContext:
    def __init__(self, *args, **kwargs): 
        self.prev_idx = 0
    def __enter__(self): 
        return self
    def __exit__(self, exc_type, exc_val, exc_tb): 
        pass

torch.cuda.device = DummyDeviceContext

# ==============================================================================
# SECTION 3: VRAM SCANNER & ASYNCHRONOUS ENGINE PROXIES (MMGP COMPATIBILITY)
# ==============================================================================
class DummyProperties:
    def __init__(self):
        self.total_memory = 8 * 1024 * 1024 * 1024  
        self.major = 8                               
        self.minor = 0
        self.name = "DirectML AMD Adapter"
torch.cuda.get_device_properties = lambda device=None: DummyProperties()

class DummyStream:
    def __init__(self, *args, **kwargs):
        self.cuda_stream = 0
        self.stream_id = 0
        self.device = torch_directml.device()
        self.index = 0
        self.device_index = 0 
        self.device_type = "cuda"    
        self.priority = 0          
        self._as_parameter_ = 0
        
    def query(self): 
        return True
    def synchronize(self): 
        pass
    def __getattr__(self, name):
        return 0

torch.cuda.default_stream = lambda device=None: DummyStream()
torch.cuda.current_stream = lambda device=None: DummyStream()
torch.cuda.Stream = DummyStream

if not hasattr(torch._C, '_cuda_getDefaultStream'):
    torch._C._cuda_getDefaultStream = lambda *args, **kwargs: 0
if not hasattr(torch._C, '_cuda_getCurrentStream'):
    torch._C._cuda_getCurrentStream = lambda *args, **kwargs: 0
if not hasattr(torch._C, '_cuda_setStream'):
    torch._C._cuda_setStream = lambda *args, **kwargs: None

# ==============================================================================
# SECTION 4: TENSOR REGISTRY INTERCEPTION & CONFIGURABLE FALLBACK ATTENTION
# ==============================================================================
_old_device_cls = torch.device

def _is_cuda_device(d):
    if isinstance(d, str) and (d == 'cuda' or d.startswith('cuda:')):
        return True
    if isinstance(d, _old_device_cls) and d.type == 'cuda':
        return True
    return False

# Explicitly check for host system RAM requests
def _is_cpu_device(d):
    if isinstance(d, str) and d == 'cpu':
        return True
    if isinstance(d, _old_device_cls) and d.type == 'cpu':
        return True
    return False

class DeviceMeta(type):
    def __instancecheck__(cls, instance):
        return isinstance(instance, _old_device_cls)
    def __subclasscheck__(cls, subclass):
        return issubclass(subclass, _old_device_cls)

class FakeDevice(metaclass=DeviceMeta):
    def __new__(cls, *args, **kwargs):
        if len(args) > 0 and isinstance(args[0], str) and args[0] == 'cpu':
            return _old_device_cls('cpu')
        if len(args) > 0 and (isinstance(args[0], str) and args[0].startswith('cuda')):
            return torch_directml.device()
        if 'type' in kwargs and kwargs['type'] == 'cuda':
            return torch_directml.device()
        return _old_device_cls(*args, **kwargs)

torch.device = FakeDevice

_old_to = torch.nn.Module.to
def _new_to(self, *args, **kwargs):
    # Hard structural short-circuit for explicit host system RAM staging requests
    if len(args) > 0 and _is_cpu_device(args[0]):
        return _old_to(self, _old_device_cls('cpu'), *args[1:], **kwargs)
    if 'device' in kwargs and _is_cpu_device(kwargs['device']):
        kwargs['device'] = _old_device_cls('cpu')
        return _old_to(self, *args, **kwargs)

    args = tuple(torch_directml.device() if _is_cuda_device(x) else x for x in args)
    if 'device' in kwargs and _is_cuda_device(kwargs['device']):
        kwargs['device'] = torch_directml.device()
    return _old_to(self, *args, **kwargs)
torch.nn.Module.to = _new_to

_old_tensor_to = torch.Tensor.to
def _new_tensor_to(self, *args, **kwargs):
    if 'non_blocking' in kwargs:
        kwargs['non_blocking'] = False
        
    # Hard structural short-circuit for explicit host system RAM staging requests
    if len(args) > 0 and _is_cpu_device(args[0]):
        return _old_tensor_to(self, _old_device_cls('cpu'), *args[1:], **kwargs)
    if 'device' in kwargs and _is_cpu_device(kwargs['device']):
        kwargs['device'] = _old_device_cls('cpu')
        return _old_tensor_to(self, *args, **kwargs)

    args = tuple(torch_directml.device() if _is_cuda_device(x) else x for x in args)
    if 'device' in kwargs and _is_cuda_device(kwargs['device']):
        kwargs['device'] = torch_directml.device()
    return _old_tensor_to(self, *args, **kwargs)
torch.Tensor.to = _new_tensor_to

def _new_cuda(self, device=None, non_blocking=False, **kwargs):
    return _old_tensor_to(self, device=torch_directml.device(), non_blocking=False)
torch.Tensor.cuda = _new_cuda

# Disable raw CUDA flash attention features; assert memory-efficient math fallbacks
torch.backends.cuda.flash_sdp_enabled = lambda: False
torch.backends.cuda.mem_efficient_sdp_enabled = lambda: True
torch.backends.cuda.math_sdp_enabled = lambda: True

_old_sdpa = torch.nn.functional.scaled_dot_product_attention if hasattr(torch.nn.functional, 'scaled_dot_product_attention') else getattr(torch, 'scaled_dot_product_attention', None)

def _new_sdpa(*args, **kwargs):
    try:
        return _old_sdpa(*args, **kwargs)
    except RuntimeError as e:
        err_msg = str(e).lower()
        if any(x in err_msg for x in ["out of memory", "allocate", "video memory"]):
            q = args[0] if len(args) > 0 else kwargs.get('query')
            k = args[1] if len(args) > 1 else kwargs.get('key')
            v = args[2] if len(args) > 2 else kwargs.get('value')
            
            if q is None or k is None or v is None:
                raise e
                
            dev = q.device

            if fallback_mode == "native":
                # STRATEGY A: Original high-speed native CPU PyTorch implementation 
                print(f"\n[DirectML Interceptor] Caught attention VRAM overflow (Shape: {list(q.shape)}). Routing calculation to Host System RAM...")
                cpu_args = tuple(x.to('cpu') if isinstance(x, torch.Tensor) else x for x in args)
                cpu_kwargs = {k: (v.to('cpu') if isinstance(v, torch.Tensor) else v) for k, v in kwargs.items()}
                
                res_cpu = _old_sdpa(*cpu_args, **cpu_kwargs)
                res_dev = torch.empty(res_cpu.shape, dtype=res_cpu.dtype, device=dev)
                res_dev.copy_(res_cpu, non_blocking=False)
                return res_dev
                    
            else:
                # STRATEGY B: Disk Serialization via manual NumPy matrix memory-mapping allocation
                print(f"\n[DirectML Interceptor] Caught attention hardware overflow (Shape: {list(q.shape)}).")
                print("[DirectML Interceptor] System Protection Engine: Routing O(N^2) Matrix via [DISK] Serialization...")
                
                q_cpu = q.detach().to('cpu').contiguous().numpy()
                k_cpu = k.detach().to('cpu').contiguous().numpy()
                v_cpu = v.detach().to('cpu').contiguous().numpy()
                
                B, H, L, E = q_cpu.shape
                _, _, S, _ = k_cpu.shape
                
                out_cpu = np.zeros((B, H, L, v_cpu.shape[-1]), dtype='float32')
                scale = 1.0 / np.sqrt(E)
                
                tmpdir = tempfile.mkdtemp()
                try:
                    for b in range(B):
                        for h in range(H):
                            mmap_path = os.path.join(tmpdir, f"head_{b}_{h}.dat")
                            
                            head_scores = np.dot(q_cpu[b, h], k_cpu[b, h].T) * scale
                            head_scores -= np.max(head_scores, axis=-1, keepdims=True)
                            exp_matrix = np.exp(head_scores)
                            softmax_matrix = exp_matrix / np.sum(exp_matrix, axis=-1, keepdims=True)
                            
                            attn_head = np.memmap(mmap_path, dtype='float32', mode='w+', shape=(L, S))
                            attn_head[:] = softmax_matrix
                            attn_head.flush()
                            
                            del head_scores, exp_matrix, softmax_matrix
                            
                            out_cpu[b, h] = np.dot(attn_head, v_cpu[b, h])
                            del attn_head
                            try:
                                os.remove(mmap_path)
                            except OSError:
                                pass
                        gc.collect()
                finally:
                    try:
                        import shutil
                        shutil.rmtree(tmpdir, ignore_errors=True)
                    except Exception:
                        pass
                
                res_dev = torch.from_numpy(out_cpu).to(device=dev, dtype=q.dtype)
                return res_dev
        raise e

torch.nn.functional.scaled_dot_product_attention = _new_sdpa
if hasattr(torch, 'scaled_dot_product_attention'):
    torch.scaled_dot_product_attention = _new_sdpa

_old_global_gather = torch.gather
def _new_global_gather(input, dim, index, *, sparse_grad=False, out=None):
    """
    Global interceptor for torch.gather.
    Applies int32 layout mutations for DirectML to prevent driver mismatches,
    and implements an automatic host CPU fallback if DirectML drops a structural parameter error.
    """
    if isinstance(input, torch.Tensor):
        if input.device.type == 'cpu':
            return _old_global_gather(input, dim, index, sparse_grad=sparse_grad, out=out)
        input = input.contiguous()
        
    if isinstance(index, torch.Tensor):
        index = index.contiguous()
        if index.dtype == torch.int64 and index.device.type != 'cpu':
            try:
                return _old_global_gather(input, dim, index.to(torch.int32), sparse_grad=sparse_grad, out=out)
            except Exception:
                pass
                
    try:
        return _old_global_gather(input, dim, index, sparse_grad=sparse_grad, out=out)
    except RuntimeError as e:
        if isinstance(input, torch.Tensor) and input.device.type != 'cpu':
            dev = input.device
            input_cpu = input.to('cpu')
            index_cpu = index.to('cpu') if isinstance(index, torch.Tensor) else index
            
            if isinstance(index_cpu, torch.Tensor) and index_cpu.dtype != torch.int64:
                index_cpu = index_cpu.to(torch.int64)
                
            res_cpu = _old_global_gather(input_cpu, dim, index_cpu, sparse_grad=sparse_grad, out=out)
            return res_cpu.to(dev)
        raise e

torch.gather = _new_global_gather

for mod_name, mod in list(sys.modules.items()):
    if mod_name.startswith("hy3dgen") and mod is not None:
        if hasattr(mod, "gather") and getattr(mod, "gather") == _old_global_gather:
            setattr(mod, "gather", _new_global_gather)
        if hasattr(mod, "torch"):
            sub_torch = getattr(mod, "torch")
            if hasattr(sub_torch, "gather"):
                sub_torch.gather = _new_global_gather

# ==============================================================================
# SECTION 4 ADDENDUM: TORCH.UNIQUE CPU ROUTING INTERCEPTOR
# ==============================================================================
_old_unique = torch.unique
_old_unique2 = torch._unique2 if hasattr(torch, '_unique2') else None

def _new_unique(input, sorted=True, return_inverse=False, return_counts=False, dim=None):
    """
    Global interceptor for torch.unique.
    DirectML lacks 'return_counts' and 'return_inverse' support. Forces a temporary 
    host CPU transition to ensure structural integrity during volume token sorting.
    """
    if isinstance(input, torch.Tensor) and input.device.type != 'cpu':
        orig_device = input.device
        input_cpu = input.to('cpu')
        
        # Route to original underlying core CPU executor
        outputs = _old_unique(input_cpu, sorted=sorted, return_inverse=return_inverse, return_counts=return_counts, dim=dim)
        
        # Send tensor sequences back out to their processing device
        if isinstance(outputs, tuple):
            return tuple(x.to(orig_device) if isinstance(x, torch.Tensor) else x for x in outputs)
        return outputs.to(orig_device)
        
    return _old_unique(input, sorted=sorted, return_inverse=return_inverse, return_counts=return_counts, dim=dim)

torch.unique = _new_unique

if _old_unique2 is not None:
    def _new_unique2(input, sorted=True, return_inverse=False, return_counts=False):
        if isinstance(input, torch.Tensor) and input.device.type != 'cpu':
            orig_device = input.device
            input_cpu = input.to('cpu')
            outputs = _old_unique2(input_cpu, sorted=sorted, return_inverse=return_inverse, return_counts=return_counts)
            if isinstance(outputs, tuple):
                return tuple(x.to(orig_device) if isinstance(x, torch.Tensor) else x for x in outputs)
            return outputs.to(orig_device)
        return _old_unique2(input, sorted=sorted, return_inverse=return_inverse, return_counts=return_counts)
    torch._unique2 = _new_unique2

# ==============================================================================
# SECTION 4 ADDENDUM: REPLICATION_PAD3D HALF-PRECISION CPU/DML UPCAST INTERCEPTOR
# ==============================================================================
_old_pad = torch.nn.functional.pad

def _new_pad(input, pad, mode='constant', value=None):
    """
    Global interceptor for torch.nn.functional.pad.
    Catches 3D replication padding calls on half-precision float tensors (Float16)
    and forces a temporary Float32 upcast to prevent 'not implemented' runtime failures.
    """
    if mode == 'replicate' and isinstance(input, torch.Tensor):
        if len(pad) == 6 and input.dtype in [torch.float16, torch.bfloat16]:
            orig_dtype = input.dtype
            input_upcast = input.to(torch.float32)
            padded = _old_pad(input_upcast, pad, mode=mode, value=value)
            return padded.to(orig_dtype)

    return _old_pad(input, pad, mode=mode, value=value)

torch.nn.functional.pad = _new_pad

for mod_name, mod in list(sys.modules.items()):
    if mod_name.startswith("hy3dgen") and mod is not None:
        if hasattr(mod, "F") and hasattr(getattr(mod, "F"), "pad"):
            sub_f = getattr(mod, "F")
            if sub_f.pad == _old_pad:
                sub_f.pad = _new_pad

# ==============================================================================
# SECTION 4 ADDENDUM: CONV3D DIRECTML VALIDATION MACRO BYPASS (CPU ROUTING)
# ==============================================================================
_old_conv3d = torch.nn.functional.conv3d

def _new_conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """
    Global interceptor for torch.nn.functional.conv3d.
    Bypasses a known bug in torch-directml where 5D tensors cause a 4D layout validation failure.
    """
    if isinstance(input, torch.Tensor) and input.device.type != 'cpu':
        dev = input.device
        input_cpu = input.to('cpu')
        weight_cpu = weight.to('cpu')
        bias_cpu = bias.to('cpu') if bias is not None else None
        
        orig_dtype = input.dtype
        if orig_dtype in [torch.float16, torch.bfloat16]:
            input_cpu = input_cpu.to(torch.float32)
            weight_cpu = weight_cpu.to(torch.float32)
            if bias_cpu is not None:
                bias_cpu = bias_cpu.to(torch.float32)
                
        res_cpu = _old_conv3d(input_cpu, weight_cpu, bias_cpu, stride, padding, dilation, groups)
        
        if orig_dtype in [torch.float16, torch.bfloat16]:
            res_cpu = res_cpu.to(orig_dtype)
            
        return res_cpu.to(dev)
        
    return _old_conv3d(input, weight, bias, stride, padding, dilation, groups)

torch.nn.functional.conv3d = _new_conv3d

# Broad-spectrum internal module namespace sweep
for mod_name, mod in list(sys.modules.items()):
    if mod_name.startswith("hy3dgen") and mod is not None:
        if hasattr(mod, "pad") and getattr(mod, "pad") == _old_pad:
            setattr(mod, "pad", _new_pad)
        if hasattr(mod, "conv3d") and getattr(mod, "conv3d") == _old_conv3d:
            setattr(mod, "conv3d", _new_conv3d)
        if hasattr(mod, "unique") and getattr(mod, "unique") == _old_unique:
            setattr(mod, "unique", _new_unique)
            
        if hasattr(mod, "F"):
            sub_f = getattr(mod, "F")
            if hasattr(sub_f, "pad") and sub_f.pad == _old_pad:
                sub_f.pad = _new_pad
            if hasattr(sub_f, "conv3d") and sub_f.conv3d == _old_conv3d:
                sub_f.conv3d = _new_conv3d

# ==============================================================================
# SECTION 5: MODEL PIPELINE LOAD INTERCEPTION (HOST RAM STAGING GATE)
# ==============================================================================
from hy3dgen.shapegen import pipelines 

if hasattr(pipelines, "Hunyuan3DDiTFlowMatchingPipeline"):
    target_class = pipelines.Hunyuan3DDiTFlowMatchingPipeline
    _old_from_pretrained = target_class.from_pretrained

    @classmethod
    def _new_from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        if 'device' in kwargs:
            kwargs['device'] = "cpu"  
        instance = _old_from_pretrained(pretrained_model_name_or_path, *args, **kwargs)
        
        if hasattr(instance, 'vae') and instance.vae is not None:
            print("[DirectML Interceptor] Isolating VAE/Autoencoder to Host System RAM to prevent TDR timeouts...")
            instance.vae = instance.vae.to('cpu')
            instance.vae.to = lambda *args, **kwargs: instance.vae
            instance.vae.cuda = lambda *args, **kwargs: instance.vae
            
            if hasattr(instance.vae, 'volume_decoder') and instance.vae.volume_decoder is not None:
                vd = instance.vae.volume_decoder
                vd.to = lambda *args, **kwargs: vd
                vd.cuda = lambda *args, **kwargs: vd
                
                # Dynamic instance-level hook to enforce CPU routing during execution loop
                _old_vd_call = vd.__call__
                def _wrapped_vd_call(latents, geo_decoder, *vd_args, **vd_kwargs):
                    print("[DirectML Interceptor] Intercepting Volume Decoder loop. Enforcing host CPU execution...")
                    
                    if hasattr(geo_decoder, 'to'):
                        geo_decoder.to('cpu')
                    if isinstance(latents, torch.Tensor):
                        latents = latents.to('cpu')
                        
                    sanitized_args = tuple(x.to('cpu') if isinstance(x, torch.Tensor) else x for x in vd_args)
                    sanitized_kwargs = {k: (v.to('cpu') if isinstance(v, torch.Tensor) else v) for k, v in vd_kwargs.items()}
                    
                    outputs = _old_vd_call(latents, geo_decoder, *sanitized_args, **sanitized_kwargs)
                    
                    if isinstance(outputs, torch.Tensor):
                        return outputs.to('cpu')
                    elif isinstance(outputs, tuple):
                        return tuple(x.to('cpu') if isinstance(x, torch.Tensor) else x for x in outputs)
                    return outputs
                
                vd.__call__ = _wrapped_vd_call

            if hasattr(instance.vae, 'geo_decoder') and instance.vae.geo_decoder is not None:
                instance.vae.geo_decoder.to = lambda *args, **kwargs: instance.vae.geo_decoder
                instance.vae.geo_decoder.cuda = lambda *args, **kwargs: instance.vae.geo_decoder

        if hasattr(instance, 'enable_flashvdm'):
            _old_flashvdm = instance.enable_flashvdm
            instance.enable_flashvdm = lambda mc_algo="mc", *f_args, **f_kwargs: _old_flashvdm(mc_algo="mc", *f_args, **f_kwargs)
        return instance

    target_class.from_pretrained = _new_from_pretrained

# ==============================================================================
# SECTION 6: LOCAL MODULE NAMESPACE INTERCEPTION (BYPASSING PRE-IMPORTED SYMBOLS)
# ==============================================================================
try:
    from hy3dgen.shapegen.models.denoisers import hunyuan3ddit
    if hasattr(hunyuan3ddit, 'scaled_dot_product_attention'):
        hunyuan3ddit.scaled_dot_product_attention = _new_sdpa
        print("[DirectML Interceptor] Secured local namespace inside hunyuan3ddit.")
except Exception as ns_err:
    print(f"[DirectML Interceptor] Skipping hunyuan3ddit namespace hook: {ns_err}")

try:
    import sys
    if 'gradio_app' in sys.modules:
        gradio_mod = sys.modules['gradio_app']
        if hasattr(gradio_mod, '_old_tensor_to'):
            gradio_mod._old_tensor_to = _new_tensor_to
            print("[DirectML Interceptor] Successfully hijacked gradio_app.py's internal _old_tensor_to reference.")
except Exception as gradio_err:
    print(f"[DirectML Interceptor] Warning: Failed to hook gradio_app module namespace: {gradio_err}")

# ==============================================================================
# SECTION 7: MMGP BACKEND MEMORY ENGINE BYPASS (PREVENT TDR DRIVER CRASHES)
# ==============================================================================
try:
    import mmgp.offload as mmgp_offload
    
    if hasattr(mmgp_offload, 'gpu_load_blocks'):
        _old_gpu_load_blocks = mmgp_offload.gpu_load_blocks
        def _new_gpu_load_blocks(self, model_id, entry_name=None, force_load=False):
            model_id_str = str(model_id).lower()
            entry_str = str(entry_name).lower() if entry_name else ""
            # Hard isolation fence for any VAE/Decoder blocks to prevent MMGP from pulling them onto DML
            if "vae" in model_id_str or "vae" in entry_str or "autoencoder" in model_id_str or "volume" in entry_str:
                return
            return _old_gpu_load_blocks(self, model_id, entry_name, force_load)
        mmgp_offload.gpu_load_blocks = _new_gpu_load_blocks

    if hasattr(mmgp_offload, 'cpu_to_gpu'):
        def _new_cpu_to_gpu(stream, blocks):
            target_dev = torch_directml.device()
            if isinstance(blocks, dict):
                for k, p in list(blocks.items()):
                    if isinstance(p, torch.Tensor):
                        # Ensure VAE components don't get routed back out by block sweeps
                        if "vae" in str(k).lower() or "volume_decoder" in str(k).lower():
                            blocks[k] = _old_tensor_to(p, torch.device('cpu'), non_blocking=False)
                        else:
                            blocks[k] = _old_tensor_to(p, target_dev, non_blocking=False)
            elif isinstance(blocks, list):
                for i, p in enumerate(blocks):
                    if isinstance(p, torch.Tensor):
                        blocks[i] = _old_tensor_to(p, target_dev, non_blocking=False)
            return
                
        mmgp_offload.cpu_to_gpu = _new_cpu_to_gpu
        print("[DirectML Interceptor] Re-anchored and synchronized raw memory offloader mechanisms.")

    # Injected VAE Structural Shield: Deep intercept on the underlying volume decoder's core module execution call
    # This acts as an immediate firewall right before torch._C._nn.pad invokes the CPU fallback crash loop
    import hy3dgen.shapegen.models.autoencoders.volume_decoders as vd_mod
    if hasattr(vd_mod, 'FlashVDMVolumeDecoder'):
        _orig_vdm_call = vd_mod.FlashVDMVolumeDecoder.__call__
        
        def _dml_safeguarded_vdm_call(self, latents, geo_decoder, *args, **kwargs):
            print("\n[DirectML Interceptor] Structural Guard Active: Enforcing hard CPU isolation block for FlashVDM volume sequence...")
            
            # 1. Force clear hardware handles and empty cache to prevent TDR timeouts before dropping down
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
            
            # 2. Push inputs explicitly to system host architecture memory structures
            if isinstance(latents, torch.Tensor):
                latents = latents.to('cpu')
            if hasattr(geo_decoder, 'to'):
                geo_decoder.to('cpu')
                
            # 3. Strip any residual DML device assignments from kwargs
            if 'device' in kwargs:
                kwargs['device'] = 'cpu'
                
            # 4. Safely evaluate structural matrix sequences directly on CPU
            res = _orig_vdm_call(self, latents, geo_decoder, *args, **kwargs)
            
            # 5. Flush host RAM and return tensor layout sequence
            gc.collect()
            if isinstance(res, torch.Tensor):
                return res.to('cpu')
            elif isinstance(res, tuple):
                return tuple(x.to('cpu') if isinstance(x, torch.Tensor) else x for x in res)
            return res

        vd_mod.FlashVDMVolumeDecoder.__call__ = _dml_safeguarded_vdm_call
        print("[DirectML Interceptor] FlashVDMVolumeDecoder interceptor compiled successfully.")

except Exception as mmgp_err:
    print(f"[DirectML Interceptor] Warning: Severe MMGP engine patch failure: {mmgp_err}")

# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

import os
import random
import shutil
import time
from glob import glob
from pathlib import Path

import gradio as gr
import torch
import trimesh
import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from mmgp import offload
import uuid

from hy3dgen.shapegen.utils import logger

MAX_SEED = 1e7


def get_example_img_list():
    print('Loading example img list ...')
    return sorted(glob('./assets/example_images/**/*.png', recursive=True))


def get_example_txt_list():
    print('Loading example txt list ...')
    txt_list = list()
    for line in open('./assets/example_prompts.txt', encoding='utf-8'):
        txt_list.append(line.strip())
    return txt_list


def get_example_mv_list():
    print('Loading example mv list ...')
    mv_list = list()
    root = './assets/example_mv_images'
    for mv_dir in os.listdir(root):
        view_list = []
        for view in ['front', 'back', 'left', 'right']:
            path = os.path.join(root, mv_dir, f'{view}.png')
            if os.path.exists(path):
                view_list.append(path)
            else:
                view_list.append(None)
        mv_list.append(view_list)
    return mv_list


def gen_save_folder(max_size=200):
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 获取所有文件夹路径
    dirs = [f for f in Path(SAVE_DIR).iterdir() if f.is_dir()]

    # 如果文件夹数量超过 max_size，删除创建时间最久的文件夹
    if len(dirs) >= max_size:
        # 按创建时间排序，最久的排在前面
        oldest_dir = min(dirs, key=lambda x: x.stat().st_ctime)
        shutil.rmtree(oldest_dir)
        print(f"Removed the oldest folder: {oldest_dir}")

    # 生成一个新的 uuid 文件夹名称
    new_folder = os.path.join(SAVE_DIR, str(uuid.uuid4()))
    os.makedirs(new_folder, exist_ok=True)
    print(f"Created new folder: {new_folder}")

    return new_folder


def export_mesh(mesh, save_folder, textured=False, type='glb'):
    if textured:
        path = os.path.join(save_folder, f'textured_mesh.{type}')
    else:
        path = os.path.join(save_folder, f'white_mesh.{type}')
    if type not in ['glb', 'obj']:
        mesh.export(path)
    else:
        mesh.export(path, include_normals=textured)
    return path


def randomize_seed_fn(seed: int, randomize_seed: bool) -> int:
    if randomize_seed:
        seed = random.randint(0, MAX_SEED)
    return seed


def build_model_viewer_html(save_folder, height=660, width=790, textured=False):
    # Remove first folder from path to make relative path
    if textured:
        related_path = f"./textured_mesh.glb"
        template_name = './assets/modelviewer-textured-template.html'
        output_html_path = os.path.join(save_folder, f'textured_mesh.html')
    else:
        related_path = f"./white_mesh.glb"
        template_name = './assets/modelviewer-template.html'
        output_html_path = os.path.join(save_folder, f'white_mesh.html')
    offset = 50 if textured else 10
    with open(os.path.join(CURRENT_DIR, template_name), 'r', encoding='utf-8') as f:
        template_html = f.read()

    with open(output_html_path, 'w', encoding='utf-8') as f:
        template_html = template_html.replace('#height#', f'{height - offset}')
        template_html = template_html.replace('#width#', f'{width}')
        template_html = template_html.replace('#src#', f'{related_path}/')
        f.write(template_html)

    rel_path = os.path.relpath(output_html_path, SAVE_DIR)
    iframe_tag = f'<iframe src="/static/{rel_path}" height="{height}" width="100%" frameborder="0"></iframe>'
    print(
        f'Find html file {output_html_path}, {os.path.exists(output_html_path)}, relative HTML path is /static/{rel_path}')

    # html_path = '/'.join(Path(output_html_path).parts[1:])
    # iframe_tag = f'<iframe src="/static/{html_path}" height="{height}" width="100%" frameborder="0"></iframe>'
    # print(f'Find html {output_html_path}, {os.path.exists(output_html_path)}')

    return f"""
        <div style='height: {height}; width: 100%;'>
        {iframe_tag}
        </div>
    """


def _gen_shape(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
):
    if not MV_MODE and image is None and caption is None:
        raise gr.Error("Please provide either a caption or an image.")
    if MV_MODE:
        if mv_image_front is None and mv_image_back is None and mv_image_left is None and mv_image_right is None:
            raise gr.Error("Please provide at least one view image.")
        image = {}
        if mv_image_front:
            image['front'] = mv_image_front
        if mv_image_back:
            image['back'] = mv_image_back
        if mv_image_left:
            image['left'] = mv_image_left
        if mv_image_right:
            image['right'] = mv_image_right

    seed = int(randomize_seed_fn(seed, randomize_seed))

    octree_resolution = int(octree_resolution)
    if caption: print('prompt is', caption)
    save_folder = gen_save_folder()
    stats = {
        'model': {
            'shapegen': f'{args.model_path}/{args.subfolder}',
            'texgen': f'{args.texgen_model_path}',
        },
        'params': {
            'caption': caption,
            'steps': steps,
            'guidance_scale': guidance_scale,
            'seed': seed,
            'octree_resolution': octree_resolution,
            'check_box_rembg': check_box_rembg,
            'num_chunks': num_chunks,
        }
    }
    time_meta = {}

    if image is None:
        start_time = time.time()
        try:
            image = t2i_worker(caption)
        except Exception as e:
            raise gr.Error(f"Text to 3D is disable. Please enable it by `python gradio_app.py --enable_t23d`.")
        time_meta['text2image'] = time.time() - start_time

    # remove disk io to make responding faster, uncomment at your will.
    # image.save(os.path.join(save_folder, 'input.png'))
    if MV_MODE:
        start_time = time.time()
        for k, v in image.items():
            if check_box_rembg or v.mode == "RGB":
                img = rmbg_worker(v.convert('RGB'))
                image[k] = img
        time_meta['remove background'] = time.time() - start_time
    else:
        if check_box_rembg or image.mode == "RGB":
            start_time = time.time()
            image = rmbg_worker(image.convert('RGB'))
            time_meta['remove background'] = time.time() - start_time

    # remove disk io to make responding faster, uncomment at your will.
    # image.save(os.path.join(save_folder, 'rembg.png'))

    # image to white model
    start_time = time.time()

    generator = torch.Generator()
    generator = generator.manual_seed(int(seed))
    outputs = i23d_worker(
        image=image,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        generator=generator,
        octree_resolution=octree_resolution,
        num_chunks=num_chunks,
        output_type='mesh'
    )
    time_meta['shape generation'] = time.time() - start_time
    logger.info("---Shape generation takes %s seconds ---" % (time.time() - start_time))

    tmp_start = time.time()
    mesh = export_to_trimesh(outputs)[0]
    time_meta['export to trimesh'] = time.time() - tmp_start

    stats['number_of_faces'] = mesh.faces.shape[0]
    stats['number_of_vertices'] = mesh.vertices.shape[0]

    stats['time'] = time_meta
    main_image = image if not MV_MODE else image['front']
    return mesh, main_image, save_folder, stats, seed


def generation_all(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
):
    start_time_0 = time.time()
    mesh, image, save_folder, stats, seed = _gen_shape(
        caption,
        image,
        mv_image_front=mv_image_front,
        mv_image_back=mv_image_back,
        mv_image_left=mv_image_left,
        mv_image_right=mv_image_right,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        octree_resolution=octree_resolution,
        check_box_rembg=check_box_rembg,
        num_chunks=num_chunks,
        randomize_seed=randomize_seed,
    )
    path = export_mesh(mesh, save_folder, textured=False)

    # tmp_time = time.time()
    # mesh = floater_remove_worker(mesh)
    # mesh = degenerate_face_remove_worker(mesh)
    # logger.info("---Postprocessing takes %s seconds ---" % (time.time() - tmp_time))
    # stats['time']['postprocessing'] = time.time() - tmp_time

    tmp_time = time.time()
    mesh = face_reduce_worker(mesh)
    logger.info("---Face Reduction takes %s seconds ---" % (time.time() - tmp_time))
    stats['time']['face reduction'] = time.time() - tmp_time

    tmp_time = time.time()
    textured_mesh = texgen_worker(mesh, image)
    logger.info("---Texture Generation takes %s seconds ---" % (time.time() - tmp_time))
    stats['time']['texture generation'] = time.time() - tmp_time
    stats['time']['total'] = time.time() - start_time_0

    textured_mesh.metadata['extras'] = stats
    path_textured = export_mesh(textured_mesh, save_folder, textured=True)
    model_viewer_html_textured = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                         textured=True)
    if args.low_vram_mode:
        torch.cuda.empty_cache()
    return (
        gr.update(value=path),
        gr.update(value=path_textured),
        model_viewer_html_textured,
        stats,
        seed,
    )


def shape_generation(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
):
    start_time_0 = time.time()
    mesh, image, save_folder, stats, seed = _gen_shape(
        caption,
        image,
        mv_image_front=mv_image_front,
        mv_image_back=mv_image_back,
        mv_image_left=mv_image_left,
        mv_image_right=mv_image_right,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        octree_resolution=octree_resolution,
        check_box_rembg=check_box_rembg,
        num_chunks=num_chunks,
        randomize_seed=randomize_seed,
    )
    path = export_mesh(mesh, save_folder, textured=False)

    # tmp_time = time.time()
    # mesh = floater_remove_worker(mesh)
    # mesh = degenerate_face_remove_worker(mesh)
    # logger.info("---Postprocessing takes %s seconds ---" % (time.time() - tmp_time))
    # stats['time']['postprocessing'] = time.time() - tmp_time

    tmp_time = time.time()
    mesh = face_reduce_worker(mesh)
    logger.info("---Face Reduction takes %s seconds ---" % (time.time() - tmp_time))
    stats['time']['face reduction'] = time.time() - tmp_time

    tmp_time = time.time()
    textured_mesh = texgen_worker(mesh, image)
    logger.info("---Texture Generation takes %s seconds ---" % (time.time() - tmp_time))
    stats['time']['texture generation'] = time.time() - tmp_time
    stats['time']['total'] = time.time() - start_time_0

    textured_mesh.metadata['extras'] = stats
    path_textured = export_mesh(textured_mesh, save_folder, textured=True)
    model_viewer_html_textured = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                         textured=True)
    torch.cuda.empty_cache()
    return (
        gr.update(value=path),
        gr.update(value=path_textured),
        model_viewer_html_textured,
        stats,
        seed,
    )


def shape_generation(
    caption=None,
    image=None,
    mv_image_front=None,
    mv_image_back=None,
    mv_image_left=None,
    mv_image_right=None,
    steps=50,
    guidance_scale=7.5,
    seed=1234,
    octree_resolution=256,
    check_box_rembg=False,
    num_chunks=200000,
    randomize_seed: bool = False,
):
    start_time_0 = time.time()
    mesh, image, save_folder, stats, seed = _gen_shape(
        caption,
        image,
        mv_image_front=mv_image_front,
        mv_image_back=mv_image_back,
        mv_image_left=mv_image_left,
        mv_image_right=mv_image_right,
        steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        octree_resolution=octree_resolution,
        check_box_rembg=check_box_rembg,
        num_chunks=num_chunks,
        randomize_seed=randomize_seed,
    )
    stats['time']['total'] = time.time() - start_time_0
    mesh.metadata['extras'] = stats

    path = export_mesh(mesh, save_folder, textured=False)
    model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH)
    if args.low_vram_mode:
        torch.cuda.empty_cache()
    return (
        gr.update(value=path),
        model_viewer_html,
        stats,
        seed,
    )


def build_app():

    if MV_MODE:
        title = 'Hunyuan3D-2mv<SUP>GP</SUP>: Image to 3D Generation with 1-4 Views'
    elif 'mini' in args.subfolder:
        title = 'Hunyuan3D-2mini<SUP>GP</SUP>: Strong 0.6B Image to Shape Generator'
    else:
        title = 'Hunyuan3D-2<SUP>GP</SUP>'
        title = 'Hunyuan3D-2mv: Image to 3D Generation with 1-4 Views'
    if 'mini' in args.subfolder:
        title = 'Hunyuan3D-2mini: Strong 0.6B Image to Shape Generator'
    if TURBO_MODE:
        title = title.replace(':', '-Turbo: Fast ')

    title_html = f"""<H1>
    <div align=center>{title}</div></H1>
    <BR>
    <div align="center"><FONT SIZE=4><B>Original model by Tencent, GPU Poor version by DeepBeepMeep. Now this great 3D video generator can run smoothly with a 6 GB rig.</B></FONT>
    </DIV>
    <BR>
    <div align="center"> H3D-2GP : <a href="https://github.com/deepbeepmeep/Hunyuan3D-2GP">Updates</a>, Original by Tencent Hunyuan3D Team -
      <a href="https://github.com/tencent/Hunyuan3D-2">Github Page</a> &ensp; 
    """
    custom_css = """
    .app.svelte-wpkpf6.svelte-wpkpf6:not(.fill_width) {
        max-width: 1480px;
    }
    .mv-image button .wrap {
        font-size: 10px;
    }

    .mv-image .icon-wrap {
        width: 20px;
    }

    """

    with gr.Blocks(theme=gr.themes.Base(), title='Hunyuan-3D-2.0', analytics_enabled=False, css=custom_css) as demo:
        gr.HTML(title_html)

        with gr.Row():
            with gr.Column(scale=3):
                with gr.Tabs(selected='tab_img_prompt') as tabs_prompt:
                    with gr.Tab('Image Prompt', id='tab_img_prompt', visible=not MV_MODE) as tab_ip:
                        image = gr.Image(label='Image', type='pil', image_mode='RGBA', height=290)

                    with gr.Tab('Text Prompt', id='tab_txt_prompt', visible=HAS_T2I and not MV_MODE) as tab_tp:
                        caption = gr.Textbox(label='Text Prompt',
                                             placeholder='HunyuanDiT will be used to generate image.',
                                             info='Example: A 3D model of a cute cat, white background')
                    with gr.Tab('MultiView Prompt', visible=MV_MODE) as tab_mv:
                        # gr.Label('Please upload at least one front image.')
                        with gr.Row():
                            mv_image_front = gr.Image(label='Front', type='pil', image_mode='RGBA', height=140,
                                                      min_width=100, elem_classes='mv-image')
                            mv_image_back = gr.Image(label='Back', type='pil', image_mode='RGBA', height=140,
                                                     min_width=100, elem_classes='mv-image')
                        with gr.Row():
                            mv_image_left = gr.Image(label='Left', type='pil', image_mode='RGBA', height=140,
                                                     min_width=100, elem_classes='mv-image')
                            mv_image_right = gr.Image(label='Right', type='pil', image_mode='RGBA', height=140,
                                                      min_width=100, elem_classes='mv-image')

                with gr.Row():
                    btn = gr.Button(value='Gen Shape', variant='primary', min_width=100)
                    btn_all = gr.Button(value='Gen Textured Shape',
                                        variant='primary',
                                        visible=HAS_TEXTUREGEN,
                                        min_width=100)

                with gr.Group():
                    file_out = gr.File(label="File", visible=False)
                    file_out2 = gr.File(label="File", visible=False)

                with gr.Tabs(selected='tab_options' if TURBO_MODE else 'tab_export'):
                    with gr.Tab("Options", id='tab_options', visible=TURBO_MODE):
                        gen_mode = gr.Radio(label='Generation Mode',
                                            info='Recommendation: Turbo for most cases, Fast for very complex cases, Standard seldom use.',
                                            choices=['Turbo', 'Fast', 'Standard'], value='Turbo')
                        decode_mode = gr.Radio(label='Decoding Mode',
                                               info='The resolution for exporting mesh from generated vectset',
                                               choices=['Low', 'Standard', 'High'],
                                               value='Standard')
                    with gr.Tab('Advanced Options', id='tab_advanced_options'):
                        with gr.Row():
                            check_box_rembg = gr.Checkbox(value=True, label='Remove Background', min_width=100)
                            randomize_seed = gr.Checkbox(label="Randomize seed", value=True, min_width=100)
                        seed = gr.Slider(
                            label="Seed",
                            minimum=0,
                            maximum=MAX_SEED,
                            step=1,
                            value=1234,
                            min_width=100,
                        )
                        with gr.Row():
                            num_steps = gr.Slider(maximum=100,
                                                  minimum=1,
                                                  value=5 if 'turbo' in args.subfolder else 30,
                                                  step=1, label='Inference Steps')
                            octree_resolution = gr.Slider(maximum=512, minimum=16, value=256, label='Octree Resolution')
                        with gr.Row():
                            cfg_scale = gr.Number(value=5.0, label='Guidance Scale', min_width=100)
                            num_chunks = gr.Slider(maximum=5000000, minimum=1000, value=8000,
                                                   label='Number of Chunks', min_width=100)
                    with gr.Tab("Export", id='tab_export'):
                        with gr.Row():
                            file_type = gr.Dropdown(label='File Type', choices=SUPPORTED_FORMATS,
                                                    value='glb', min_width=100)
                            reduce_face = gr.Checkbox(label='Simplify Mesh', value=False, min_width=100)
                            export_texture = gr.Checkbox(label='Include Texture', value=False,
                                                         visible=False, min_width=100)
                        target_face_num = gr.Slider(maximum=1000000, minimum=100, value=10000,
                                                    label='Target Face Number')
                        with gr.Row():
                            confirm_export = gr.Button(value="Transform", min_width=100)
                            file_export = gr.DownloadButton(label="Download", variant='primary',
                                                            interactive=False, min_width=100)

            with gr.Column(scale=6):
                with gr.Tabs(selected='gen_mesh_panel') as tabs_output:
                    with gr.Tab('Generated Mesh', id='gen_mesh_panel'):
                        html_gen_mesh = gr.HTML(HTML_OUTPUT_PLACEHOLDER, label='Output')
                    with gr.Tab('Exporting Mesh', id='export_mesh_panel'):
                        html_export_mesh = gr.HTML(HTML_OUTPUT_PLACEHOLDER, label='Output')
                    with gr.Tab('Mesh Statistic', id='stats_panel'):
                        stats = gr.Json({}, label='Mesh Stats')

            with gr.Column(scale=3 if MV_MODE else 2):
                with gr.Tabs(selected='tab_img_gallery') as gallery:
                    with gr.Tab('Image to 3D Gallery', id='tab_img_gallery', visible=not MV_MODE) as tab_gi:
                        with gr.Row():
                            gr.Examples(examples=example_is, inputs=[image],
                                        label=None, examples_per_page=18)

                    with gr.Tab('Text to 3D Gallery', id='tab_txt_gallery', visible=HAS_T2I and not MV_MODE) as tab_gt:
                        with gr.Row():
                            gr.Examples(examples=example_ts, inputs=[caption],
                                        label=None, examples_per_page=18)
                    with gr.Tab('MultiView to 3D Gallery', id='tab_mv_gallery', visible=MV_MODE) as tab_mv:
                        with gr.Row():
                            gr.Examples(examples=example_mvs,
                                        inputs=[mv_image_front, mv_image_back, mv_image_left, mv_image_right],
                                        label=None, examples_per_page=6)

        gr.HTML(f"""
        <div align="center">
        Activated Model - Shape Generation ({args.model_path}/{args.subfolder}) ; Texture Generation ({'Hunyuan3D-2' if HAS_TEXTUREGEN else 'Unavailable'})
        </div>
        """)

        if not HAS_TEXTUREGEN:
            gr.HTML("""
            <div style="margin-top: 5px;"  align="center">
                <b>Warning: </b>
                Texture synthesis is disable due to missing requirements,
                 please install requirements following <a href="https://github.com/Tencent/Hunyuan3D-2?tab=readme-ov-file#install-requirements">README.md</a>to activate it.
            </div>
            """)
        if not args.enable_t23d:
            gr.HTML("""
            <div style="margin-top: 5px;"  align="center">
                <b>Warning: </b>
                Text to 3D is disable. To activate it, please run `python gradio_app.py --enable_t23d`.
            </div>
            """)

        tab_ip.select(fn=lambda: gr.update(selected='tab_img_gallery'), outputs=gallery)
        if HAS_T2I:
            tab_tp.select(fn=lambda: gr.update(selected='tab_txt_gallery'), outputs=gallery)

        btn.click(
            shape_generation,
            inputs=[
                caption,
                image,
                mv_image_front,
                mv_image_back,
                mv_image_left,
                mv_image_right,
                num_steps,
                cfg_scale,
                seed,
                octree_resolution,
                check_box_rembg,
                num_chunks,
                randomize_seed,
            ],
            outputs=[file_out, html_gen_mesh, stats, seed]
        ).then(
            lambda: (gr.update(visible=False, value=False), gr.update(interactive=True), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[export_texture, reduce_face, confirm_export, file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        btn_all.click(
            generation_all,
            inputs=[
                caption,
                image,
                mv_image_front,
                mv_image_back,
                mv_image_left,
                mv_image_right,
                num_steps,
                cfg_scale,
                seed,
                octree_resolution,
                check_box_rembg,
                num_chunks,
                randomize_seed,
            ],
            outputs=[file_out, file_out2, html_gen_mesh, stats, seed]
        ).then(
            lambda: (gr.update(visible=True, value=True), gr.update(interactive=False), gr.update(interactive=True),
                     gr.update(interactive=False)),
            outputs=[export_texture, reduce_face, confirm_export, file_export],
        ).then(
            lambda: gr.update(selected='gen_mesh_panel'),
            outputs=[tabs_output],
        )

        def on_gen_mode_change(value):
            if value == 'Turbo':
                return gr.update(value=5)
            elif value == 'Fast':
                return gr.update(value=10)
            else:
                return gr.update(value=30)

        gen_mode.change(on_gen_mode_change, inputs=[gen_mode], outputs=[num_steps])

        def on_decode_mode_change(value):
            if value == 'Low':
                return gr.update(value=196)
            elif value == 'Standard':
                return gr.update(value=256)
            else:
                return gr.update(value=384)

        decode_mode.change(on_decode_mode_change, inputs=[decode_mode], outputs=[octree_resolution])

        def on_export_click(file_out, file_out2, file_type, reduce_face, export_texture, target_face_num):
            if file_out is None:
                raise gr.Error('Please generate a mesh first.')

            print(f'exporting {file_out}')
            print(f'reduce face to {target_face_num}')
            if export_texture:
                mesh = trimesh.load(file_out2)
                save_folder = gen_save_folder()
                path = export_mesh(mesh, save_folder, textured=True, type=file_type)

                # for preview
                save_folder = gen_save_folder()
                _ = export_mesh(mesh, save_folder, textured=True)
                model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                            textured=True)
            else:
                mesh = trimesh.load(file_out)
                mesh = floater_remove_worker(mesh)
                mesh = degenerate_face_remove_worker(mesh)
                if reduce_face:
                    mesh = face_reduce_worker(mesh, target_face_num)
                save_folder = gen_save_folder()
                path = export_mesh(mesh, save_folder, textured=False, type=file_type)

                # for preview
                save_folder = gen_save_folder()
                _ = export_mesh(mesh, save_folder, textured=False)
                model_viewer_html = build_model_viewer_html(save_folder, height=HTML_HEIGHT, width=HTML_WIDTH,
                                                            textured=False)
            print(f'export to {path}')
            return model_viewer_html, gr.update(value=path, interactive=True)

        confirm_export.click(
            lambda: gr.update(selected='export_mesh_panel'),
            outputs=[tabs_output],
        ).then(
            on_export_click,
            inputs=[file_out, file_out2, file_type, reduce_face, export_texture, target_face_num],
            outputs=[html_export_mesh, file_export]
        )

    return demo

def replace_property_getter(instance, property_name, new_getter):
    # Get the original class and property
    original_class = type(instance)
    original_property = getattr(original_class, property_name)
    
    # Create a custom subclass for this instance
    custom_class = type(f'Custom{original_class.__name__}', (original_class,), {})
    
    # Create a new property with the new getter but same setter
    new_property = property(new_getter, original_property.fset)
    setattr(custom_class, property_name, new_property)
    
    # Change the instance's class
    instance.__class__ = custom_class
    
    return instance

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, default='tencent/Hunyuan3D-2mini')
    parser.add_argument("--subfolder", type=str, default='hunyuan3d-dit-v2-mini')
    parser.add_argument("--texgen_model_path", type=str, default='tencent/Hunyuan3D-2')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--host', type=str, default='0.0.0.0')
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--mc_algo', type=str, default='dmc')
    parser.add_argument('--cache-path', type=str, default='gradio_cache')
    parser.add_argument('--enable_t23d', action='store_true')
    parser.add_argument('--profile', type=str, default="3")
    parser.add_argument('--verbose', type=str, default="1")

    parser.add_argument('--disable_tex', action='store_true')
    parser.add_argument('--enable_flashvdm', action='store_true')
    parser.add_argument('--low-vram-mode', action='store_true')
    parser.add_argument('--compile', action='store_true')
    parser.add_argument('--mini', action='store_true')
    parser.add_argument('--turbo', action='store_true')
    parser.add_argument('--mv', action='store_true')
    parser.add_argument('--h2', action='store_true')


    args = parser.parse_args()

    if args.mini:
        args.model_path = "tencent/Hunyuan3D-2mini"
        args.subfolder=  "hunyuan3d-dit-v2-mini"
        args.texgen_model_path = "tencent/Hunyuan3D-2"

    if args.mv:
        args.model_path = "tencent/Hunyuan3D-2mv"
        args.subfolder=  "hunyuan3d-dit-v2-mv"
        args.texgen_model_path = "tencent/Hunyuan3D-2"


    if args.h2:
        args.model_path = "tencent/Hunyuan3D-2"
        args.subfolder=  "hunyuan3d-dit-v2-0"
        args.texgen_model_path = "tencent/Hunyuan3D-2"

    if args.turbo:
        args.subfolder= args.subfolder  + "-turbo"
        args.enable_flashvdm = True

    SAVE_DIR = args.cache_path
    os.makedirs(SAVE_DIR, exist_ok=True)

    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
    MV_MODE = 'mv' in args.model_path
    TURBO_MODE = 'turbo' in args.subfolder

    HTML_HEIGHT = 690 if MV_MODE else 650
    HTML_WIDTH = 500


    HTML_OUTPUT_PLACEHOLDER = f'''
    <div style='height: {650}px; width: 100%; border-radius: 8px; border-color: #e5e7eb; border-style: solid; border-width: 1px; display: flex; justify-content: center; align-items: center;'>
      <div style='text-align: center; font-size: 16px; color: #6b7280;'>
        <p style="color: #8d8d8d;">Welcome to Hunyuan3D!</p>
        <p style="color: #8d8d8d;">No mesh here.</p>
      </div>
    </div>
    '''


    INPUT_MESH_HTML = """
    <div style='height: 490px; width: 100%; border-radius: 8px; 
    border-color: #e5e7eb; order-style: solid; border-width: 1px;'>
    </div>
    """
    example_is = get_example_img_list()
    example_ts = get_example_txt_list()
    torch.set_default_device("cpu")
    # try:
    #     from hy3dgen.texgen import Hunyuan3DPaintPipeline
    example_mvs = get_example_mv_list()

    SUPPORTED_FORMATS = ['glb', 'obj', 'ply', 'stl']

    HAS_TEXTUREGEN = False
    if not args.disable_tex:
        try:
            from hy3dgen.texgen import Hunyuan3DPaintPipeline

            texgen_worker = Hunyuan3DPaintPipeline.from_pretrained(args.texgen_model_path)
            # texgen_worker.enable_model_cpu_offload()
            # Not help much, ignore for now.
            # if args.compile:
            #     texgen_worker.models['delight_model'].pipeline.unet.compile()
            #     texgen_worker.models['delight_model'].pipeline.vae.compile()
            #     texgen_worker.models['multiview_model'].pipeline.unet.compile()
            #     texgen_worker.models['multiview_model'].pipeline.vae.compile()
            HAS_TEXTUREGEN = True
        except Exception as e:
            print(e)
            print("Failed to load texture generator.")
            print('Please try to install requirements by following README.md')
            HAS_TEXTUREGEN = False

    HAS_T2I = False
    if args.enable_t23d:
        from hy3dgen.text2image import HunyuanDiTPipeline

        t2i_worker = HunyuanDiTPipeline('Tencent-Hunyuan/HunyuanDiT-v1.1-Diffusers-Distilled')
        HAS_T2I = True

    from hy3dgen.shapegen import FaceReducer, FloaterRemover, DegenerateFaceRemover, MeshSimplifier, \
        Hunyuan3DDiTFlowMatchingPipeline
    from hy3dgen.shapegen.pipelines import export_to_trimesh
    from hy3dgen.rembg import BackgroundRemover

    rmbg_worker = BackgroundRemover()
    i23d_worker = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        args.model_path,
        subfolder=args.subfolder,
        use_safetensors=True,
        device=args.device,
    )
    if args.enable_flashvdm:
        mc_algo = 'mc' if args.device in ['cpu', 'mps'] else args.mc_algo
        i23d_worker.enable_flashvdm(mc_algo=mc_algo)
    if args.compile:
        i23d_worker.compile()

    floater_remove_worker = FloaterRemover()
    degenerate_face_remove_worker = DegenerateFaceRemover()
    face_reduce_worker = FaceReducer()
  
    profile = int(args.profile) 
    kwargs = {}
    replace_property_getter(i23d_worker, "_execution_device", lambda self : "cuda")
    pipe = offload.extract_models("i23d_worker", i23d_worker)
    if HAS_TEXTUREGEN:
        pipe.update(  offload.extract_models( "texgen_worker", texgen_worker))
        texgen_worker.models["multiview_model"].pipeline.vae.use_slicing = True
    if HAS_T2I:
        pipe.update(  offload.extract_models( "t2i_worker", t2i_worker))
        

    if profile < 5:
        kwargs["pinnedMemory"] = "i23d_worker/model"
    if profile !=1 and profile !=3:
        kwargs["budgets"] = { "*" : 2200 }
    offload.default_verboseLevel = verboseLevel = int(args.verbose)
    offload.profile(pipe, profile_no = profile, verboseLevel = int(args.verbose), **kwargs)


    # https://discuss.huggingface.co/t/how-to-serve-an-html-file/33921/2
    # create a FastAPI app
    app = FastAPI()
    # create a static directory to store the static files
    static_dir = Path(SAVE_DIR).absolute()
    static_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/static", StaticFiles(directory=static_dir, html=True), name="static")
    shutil.copytree('./assets/env_maps', os.path.join(static_dir, 'env_maps'), dirs_exist_ok=True)

    if args.low_vram_mode:
        torch.cuda.empty_cache()
    demo = build_app()
    app = gr.mount_gradio_app(app, demo, path="/")
    uvicorn.run(app, host=args.host, port=args.port, workers=1)
