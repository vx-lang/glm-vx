"""Compiler-contract regressions of build_ptx.sh (adapt_ir.awk under every awk at hand); the integration tests
compile actual Vx to PTX."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / 'build_ptx.sh'
AWKS = [a for a in (['gawk'], ['mawk'], ['busybox', 'awk']) if shutil.which(a[0])] or [['awk']]


def run_awk(awk, mode, text, **values):
    """adapt_ir.awk's MODE on TEXT: (standard output, the entries file), or ValueError with its message."""
    with tempfile.TemporaryDirectory() as temp:
        source, entries = Path(temp, 'in'), Path(temp, 'entries')
        source.write_text(text)
        command = [*awk, '-f', str(HERE / 'json.awk'), '-f', str(HERE / 'adapt_ir.awk'), '-v', f'MODE={mode}',
                   '-v', f'ENTRIES_OUT={entries}']
        for name, value in values.items():
            command += ['-v', f'{name}={value}']
        result = subprocess.run(command + [str(source)], capture_output=True, text=True)
        if result.returncode:
            raise ValueError(result.stderr.strip())
        return result.stdout, entries.read_text().split() if entries.exists() else []


def build(*args, **kwargs):
    return subprocess.run(['bash', str(BUILD), *map(str, args)], capture_output=True, text=True, **kwargs)


VALID = '''declare i32 @vx_gpu_thread_idx_x()
define void @glm_vx_gpu_test(ptr %0, i32 %1) {
  %3 = call i32 @vx_gpu_thread_idx_x()
  ret void
}
'''


class ContractTests(unittest.TestCase):
    def each_awk(self):
        return AWKS

    def adapter_ir(self, awk, ir, shared):
        return run_awk(awk, 'adapt', ir, SHARED=shared)

    def validate_ptx(self, awk, ptx, entries):
        return run_awk(awk, 'json', ptx, ENTRIES=' '.join(entries), ARCH='sm_80')

    def test_maps_kernel_and_index(self):
        for awk in self.each_awk():
            ir, entries = self.adapter_ir(awk, VALID, 256)
            self.assertEqual(entries, ['glm_vx_gpu_test'])
            self.assertIn('define ptx_kernel void', ir)
            self.assertIn('llvm.nvvm.read.ptx.sreg.tid.x', ir)
            self.assertNotIn('declare i32 @vx_gpu_thread_idx_x', ir)

    def test_rejects_host_external(self):
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'unsupported external'):
                self.adapter_ir(awk, VALID + 'declare i32 @printf(ptr, ...)\n', 256)

    def test_failed_check_message_is_dropped_and_abort_traps(self):
        # Vx #2215: a failed check writes its message with vx_stderr_write, then aborts.
        ir = VALID.replace('  ret void\n}', '  %4 = call i64 @vx_stderr_write(ptr %0, i64 5)\n  call void @abort()\n  ret void\n}')
        ir += 'declare i64 @vx_stderr_write(ptr, i64)\ndeclare void @abort()\n'
        for awk in self.each_awk():
            out, _ = self.adapter_ir(awk, ir, 256)
            self.assertIn('define internal i64 @vx_stderr_write(ptr %msg, i64 %len)', out)
            self.assertIn('call void @llvm.trap()', out)
            self.assertNotIn('declare i64 @vx_stderr_write', out)

    def test_failed_check_message_through_libc_write_is_dropped(self):
        # Vx #2230: the message goes to libc's write(2, msg, len) instead.
        ir = VALID.replace('  ret void\n}', '  %4 = call i64 @write(i32 2, ptr %0, i64 5)\n  call void @abort()\n  ret void\n}')
        ir += 'declare i64 @write(i32, ptr, i64)\ndeclare void @abort()\n'
        for awk in self.each_awk():
            out, _ = self.adapter_ir(awk, ir, 256)
            self.assertIn('define internal i64 @write(i32 %fd, ptr %msg, i64 %len)', out)
            self.assertIn('call void @llvm.trap()', out)
            self.assertNotIn('declare i64 @write', out)

    def test_rejects_index_abi_mismatch(self):
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'ABI mismatch'):
                self.adapter_ir(awk, VALID.replace('declare i32', 'declare i64'), 256)

    def test_rejects_nonvoid_kernel(self):
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'return void'):
                self.adapter_ir(awk, VALID.replace('define void', 'define i32'), 256)

    def test_rejects_tensor_descriptor(self):
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'unsupported entry parameter'):
                self.adapter_ir(awk, VALID.replace('ptr %0', '{ptr, i64} %0'), 256)

    def test_rejects_host_triple(self):
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'host target'):
                self.adapter_ir(awk, 'target triple = "x86_64-linux-gnu"\n' + VALID, 256)

    def test_rejects_missing_kernel(self):
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'no glm_vx_gpu_'):
                self.adapter_ir(awk, VALID.replace('glm_vx_gpu_test', 'main'), 256)

    def test_rejects_an_unresolved_call(self):
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'unresolved function call'):
                self.adapter_ir(awk, VALID.replace('  ret void\n}', '  call void @elsewhere()\n  ret void\n}'), 256)

    def test_convergent_ops(self):
        for awk in self.each_awk():
            ir, _ = self.adapter_ir(awk, VALID + 'declare void @vx_gpu_barrier()\n'
                                    + 'declare float @vx_gpu_shuffle_down_f32(float, i32)\n', 256)
            self.assertIn('alwaysinline convergent', ir)
            self.assertIn('i32 -1, float %value, i32 %lane, i32 31', ir)

    def test_rejects_ptx_calls_and_missing_threads(self):
        entry = '.visible .entry glm_vx_gpu_test() { %tid.x; }'
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'device call'):
                self.validate_ptx(awk, entry + '\ncall.uni foo;', ['glm_vx_gpu_test'])
            with self.assertRaisesRegex(ValueError, 'no hardware'):
                self.validate_ptx(awk, entry.replace('%tid.x', ''), ['glm_vx_gpu_test'])
            with self.assertRaisesRegex(ValueError, 'entries differ'):
                self.validate_ptx(awk, entry, ['glm_vx_gpu_other'])
            with self.assertRaisesRegex(ValueError, 'does not match requested architecture'):
                self.validate_ptx(awk, entry, ['glm_vx_gpu_test'])

    def test_ptxas_checks_the_device_arch(self):
        # sm_80 PTX is assembled for the real device (an H100 is sm_90), never for an older one. The arch is
        # checked before anything is compiled: the accepted ones fail later, at the missing source.
        for requested in ('sm_80', 'sm_90', 'sm_90a'):
            result = build('--source', 'missing.vx', '--output', 'x.ptx', '--ptxas-arch', requested)
            self.assertIn('no source', result.stderr)
        self.assertIn('older than the PTX target', build('--source', 'm.vx', '--output', 'x.ptx', '--arch', 'sm_90',
                                                        '--ptxas-arch', 'sm_80').stderr)
        self.assertIn('look like sm_90', build('--source', 'm.vx', '--output', 'x.ptx', '--ptxas-arch', 'compute_90').stderr)
        self.assertIn('--arch must be one of', build('--source', 'm.vx', '--output', 'x.ptx', '--arch', 'sm_100').stderr)

    def test_real_vx_device_math(self):
        # Missing tools is a test failure, not a skipped/passing compilation.
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'probe.ptx'
            result = build('--source', HERE / 'probe.vx', '--output', output)
            self.assertEqual(result.returncode, 0, result.stderr)
            ptx = output.read_text()
            for token in ('.visible .entry glm_vx_gpu_probe', '%tid.x', '%ctaid.x',
                          '%ntid.x', 'ex2.approx.ftz.f32', 'sqrt.rn.f32'):
                self.assertIn(token, ptx)

    def test_real_numerical_kernels(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'kernels.ptx'
            result = build('--source', HERE.parent / 'kernels.vx', '--output', output)
            self.assertEqual(result.returncode, 0, result.stderr)
            ptx = output.read_text()
            for name in ('rmsnorm', 'softmax', 'router', 'residual_rmsnorm',
                         'swiglu', 'rope_glm', 'matvec', 'index_scores', 'mla_partial', 'mla_merge',
                         'index_scores_at', 'mla_partial_at', 'mla_merge_at', 'store_row',
                         'rmsnorm_rows', 'softmax_rows'):
                self.assertIn('.visible .entry glm_vx_gpu_' + name + '(', ptx)
            for token in ('shfl.sync.idx', 'shfl.sync.down', 'bar.sync', '.shared'):
                self.assertIn(token, ptx)

    def test_mma_adapter_contract(self):
        declaration = 'declare void @vx_gpu_mma_tf32_m16n8k8(ptr, i32, ' + ', '.join(['float'] * 10) + ')\n'
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, '320 shared'):
                self.adapter_ir(awk, VALID + declaration, 256)
            with self.assertRaisesRegex(ValueError, 'ABI mismatch'):
                self.adapter_ir(awk, VALID + declaration.replace('ptr, i32', 'ptr, i64'), 320)
            ir, _ = self.adapter_ir(awk, VALID + declaration, 320)
            self.assertIn('mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32', ir)
            self.assertEqual(ir.count('cvt.rna.tf32.f32'), 6)
            self.assertIn('sideeffect', ir)
            self.assertIn(') convergent', ir)

    def test_tensor_core_entry_cannot_be_scalar_relabel(self):
        fake = '.visible .entry glm_vx_gpu_gemm_tf32() { %tid.x; }'
        for awk in self.each_awk():
            with self.assertRaisesRegex(ValueError, 'missing required PTX'):
                self.validate_ptx(awk, fake, ['glm_vx_gpu_gemm_tf32'])

    def test_real_vx_tensor_core_gemm(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'gemm.ptx'
            command = ['--source', HERE.parent / 'gemm.vx', '--output', output, '--shared-floats', '320']
            result = build(*command)
            self.assertEqual(result.returncode, 0, result.stderr)
            ptx = output.read_text()
            for token in ('mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32',
                          'cvt.rna.tf32.f32', 'ld.shared.', 'st.shared.', 'bar.sync'):
                self.assertIn(token, ptx)
            previous = ptx
            failed = build(*command, '--arch', 'sm_75')
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn('requires sm_80', failed.stderr)
            self.assertEqual(output.read_text(), previous)

    def test_failed_assembly_preserves_previous_output(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            output = directory / 'probe.ptx'
            output.write_text('previous build')
            assembler = directory / 'failing-ptxas'
            assembler.write_text('#!/bin/sh\nif [ "$1" = "--version" ]; then echo test-assembler; exit 0; fi\nexit 42\n')
            assembler.chmod(0o700)
            result = build('--source', HERE / 'probe.vx', '--output', output, '--ptxas', assembler)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('NVIDIA ptxas failed (42)', result.stderr)
            self.assertEqual(output.read_text(), 'previous build')
            self.assertFalse(output.with_suffix('.json').exists())


if __name__ == '__main__':
    unittest.main()
