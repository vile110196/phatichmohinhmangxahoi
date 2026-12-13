"""Small NVRTC/driver bridge using the CUDA libraries bundled with PyTorch."""
import ctypes as C
from pathlib import Path
import torch


class CudaModule:
    def __init__(self,source,dim,history_k):
        torch.cuda.init()
        libdir=Path(torch.__file__).parent/'lib'
        self.nv=C.WinDLL(str(libdir/'nvrtc64_120_0.dll'))
        self.driver=C.WinDLL('nvcuda.dll')
        self.nv.nvrtcCreateProgram.argtypes=[C.POINTER(C.c_void_p),C.c_char_p,C.c_char_p,C.c_int,C.c_void_p,C.c_void_p]
        self.nv.nvrtcCompileProgram.argtypes=[C.c_void_p,C.c_int,C.POINTER(C.c_char_p)]
        for name in ['nvrtcGetPTXSize','nvrtcGetProgramLogSize']:
            getattr(self.nv,name).argtypes=[C.c_void_p,C.POINTER(C.c_size_t)]
        for name in ['nvrtcGetPTX','nvrtcGetProgramLog']:
            getattr(self.nv,name).argtypes=[C.c_void_p,C.c_void_p]
        self.nv.nvrtcDestroyProgram.argtypes=[C.POINTER(C.c_void_p)]
        self.driver.cuModuleLoadData.argtypes=[C.POINTER(C.c_void_p),C.c_void_p]
        self.driver.cuModuleGetFunction.argtypes=[C.POINTER(C.c_void_p),C.c_void_p,C.c_char_p]
        self.driver.cuModuleGetGlobal_v2.argtypes=[C.POINTER(C.c_uint64),C.POINTER(C.c_size_t),C.c_void_p,C.c_char_p]
        self.driver.cuMemcpyHtoD_v2.argtypes=[C.c_uint64,C.c_void_p,C.c_size_t]
        self.driver.cuLaunchKernel.argtypes=[C.c_void_p]+[C.c_uint]*7+[C.c_void_p,C.POINTER(C.c_void_p),C.c_void_p]
        code=source.replace('DIM_VALUE',str(dim)).replace('HISTORY_VALUE',str(history_k)).encode()
        program=C.c_void_p();self.check(self.nv.nvrtcCreateProgram(C.byref(program),code,b'tgn_fused.cu',0,None,None),'create NVRTC program')
        major,minor=torch.cuda.get_device_capability()
        options=(C.c_char_p*2)(f'--gpu-architecture=compute_{major}{minor}'.encode(),b'--std=c++14')
        result=self.nv.nvrtcCompileProgram(program,2,options)
        size=C.c_size_t();self.nv.nvrtcGetProgramLogSize(program,C.byref(size))
        log=C.create_string_buffer(size.value);self.nv.nvrtcGetProgramLog(program,log)
        if result:raise RuntimeError('NVRTC compilation failed: '+log.value.decode(errors='replace'))
        self.check(self.nv.nvrtcGetPTXSize(program,C.byref(size)),'PTX size')
        ptx=C.create_string_buffer(size.value);self.check(self.nv.nvrtcGetPTX(program,ptx),'PTX')
        self.module=C.c_void_p();self.check(self.driver.cuModuleLoadData(C.byref(self.module),ptx),'load CUDA module')
        self.nv.nvrtcDestroyProgram(C.byref(program));self.functions={}

    @staticmethod
    def check(result,operation):
        if result:raise RuntimeError(f'{operation}: CUDA/NVRTC status {result}')

    def constant(self,name,array):
        ptr=C.c_uint64();size=C.c_size_t()
        self.check(self.driver.cuModuleGetGlobal_v2(C.byref(ptr),C.byref(size),self.module,name.encode()),'constant '+name)
        if array.nbytes!=size.value:raise ValueError('CUDA constant size mismatch: '+name)
        self.check(self.driver.cuMemcpyHtoD_v2(ptr,C.c_void_p(array.ctypes.data),array.nbytes),'copy '+name)

    def launch(self,name,threads,args):
        if name not in self.functions:
            function=C.c_void_p();self.check(self.driver.cuModuleGetFunction(C.byref(function),self.module,name.encode()),'kernel '+name)
            self.functions[name]=function
        values=[C.c_void_p(a.data_ptr()) if torch.is_tensor(a) else a for a in args]
        pointers=(C.c_void_p*len(values))(*[C.cast(C.byref(v),C.c_void_p).value for v in values])
        stream=C.c_void_p(torch.cuda.current_stream().cuda_stream)
        self.check(self.driver.cuLaunchKernel(self.functions[name],(threads+255)//256,1,1,256,1,1,0,stream,pointers,None),'launch '+name)
