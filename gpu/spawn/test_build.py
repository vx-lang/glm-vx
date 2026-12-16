"""build_kernel.sh's contract: vxc's manifest in our form and the check of it against the PTX (spawn.awk), under
every awk at hand (gawk, mawk, busybox: the build needs only POSIX awk). The integration tests compile real Vx and
run only when VXC points at a vxc with --emit-ptx."""
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = HERE / 'build_kernel.sh'
AWKS = [a for a in (['gawk'], ['mawk'], ['busybox', 'awk']) if shutil.which(a[0])] or [['awk']]


@pytest.fixture(params=AWKS, ids=lambda a: a[0])
def awk(request):
    return request.param


def spawn(awk, mode, *files, **values):
    """spawn.awk's MODE on FILES with -v VALUES: its standard output, or ValueError with its message."""
    command = [*awk, '-f', str(ROOT / 'gpu/toolchain/json.awk'), '-f', str(HERE / 'spawn.awk'), '-v', f'MODE={mode}']
    for name, value in values.items():
        command += ['-v', f'{name}={value}']
    result = subprocess.run(command + [str(f) for f in files], capture_output=True, text=True)
    if result.returncode:
        raise ValueError(result.stderr.strip())
    return result.stdout


def with_files(**texts):
    """A temporary folder holding each NAME=TEXT as the file NAME (`_` for `.`)."""
    folder = tempfile.TemporaryDirectory()
    for name, text in texts.items():
        Path(folder.name, name.replace('_', '.')).write_text(text if isinstance(text, str) else json.dumps(text))
    return folder


def vx_manifest(vx_params, **kernel):
    return {'kernels': [{'name': 'K', 'params': vx_params, 'launch': {'block': 256, 'grid': [1]}, **kernel}],
            'target': 'sm_80'}


def kernel_params(awk, vx_params):
    """vxc's parameter list in our form (spawn.awk's params mode)."""
    with with_files(m_json=vx_manifest(vx_params)) as d:
        return json.loads(spawn(awk, 'params', Path(d, 'm.json')))


def check(awk, ptx, vx_params, **kernel):
    """vxc's manifest of one kernel K taking vx_params, checked against ptx: our manifest's params."""
    if not re.search(r'^\.target ', ptx, re.M):
        ptx = '.version 7.6\n.target sm_80\n.address_size 64\n' + ptx
    with with_files(m_json=vx_manifest(vx_params, **kernel), k_ptx=ptx) as d:
        return json.loads(spawn(awk, 'json', Path(d, 'm.json'), Path(d, 'k.ptx'), ARCH='sm_80'))['params']


# vxc --emit-ptx output for add.vx: out, a, b as rank-1 memref descriptors, then n.
ADD_PTX = '.visible .entry K(\n' + ''.join(f'''\t.param .u64 .ptr .align 1 K_param_{5 * m},
\t.param .u64 .ptr .align 1 K_param_{1 + 5 * m},
\t.param .u64 K_param_{2 + 5 * m},
\t.param .u64 K_param_{3 + 5 * m},
\t.param .u64 K_param_{4 + 5 * m},
''' for m in range(3)) + '''\t.param .u32 K_param_15
)
{
\tld.param.b64 \t%rd4, [K_param_1];
\tcvta.to.global.u64 \t%rd1, %rd4;
\tld.param.b64 \t%rd5, [K_param_6];
\tcvta.to.global.u64 \t%rd2, %rd5;
\tld.param.b64 \t%rd6, [K_param_11];
\tcvta.to.global.u64 \t%rd3, %rd6;
\tld.param.b32 \t%r2, [K_param_15];
\tadd.s64 \t%rd8, %rd2, %rd7;
\tld.global.b32 \t%r7, [%rd8];
\tadd.s64 \t%rd9, %rd3, %rd7;
\tld.global.b32 \t%r8, [%rd9];
\tadd.rn.f32 \t%r9, %r7, %r8;
\tadd.s64 \t%rd10, %rd1, %rd7;
\tst.global.b32 \t[%rd10], %r9;
\tret;
}
'''


def vx_param(name, vx_type):
    """One parameter as vxc's manifest writes it."""
    if 'Tensor<' in vx_type:
        element = vx_type.split('<')[1].split(',')[0]
        return {'name': name, 'type': vx_type, 'mutable': vx_type.startswith('&mut '), 'kind': 'tensor',
                'element': {'u16': 'i16', 'u8': 'i8'}.get(element, element), 'rank': 1, 'words': 5}
    return {'name': name, 'type': vx_type, 'mutable': False, 'kind': 'scalar', 'element': vx_type, 'words': 1}


def params(text):
    """'out: mut f32[?], a: f32[?], n: i32' -> vxc's parameter list."""
    result = []
    for item in text.split(','):
        name, kind = (s.strip() for s in item.split(':'))
        if kind.endswith('[?]'):
            ref = '&mut ' if kind.startswith('mut ') else '&'
            kind = f'{ref}Tensor<{kind.removeprefix("mut ")[:-3]}, [?], Memory::HBM>'
        result.append(vx_param(name, kind))
    return result


def test_kernel_params_takes_the_element_from_the_vx_type(awk):
    ps = kernel_params(awk, [vx_param('w', '&Tensor<u16, [?], Memory::HBM>'), vx_param('out', '&mut Tensor<f32, [?], Memory::HBM>'),
                             vx_param('n', 'i32')])
    assert [(p['kind'], p.get('element'), p.get('mut')) for p in ps] == [('memref', 'u16', False), ('memref', 'f32', True),
                                                                         ('scalar', None, None)]


@pytest.mark.parametrize('change', [{'mutable': True}, {'rank': 5, 'words': 13}, {'rank': 2, 'words': 5},
                                    {'type': '&Tensor<f64, [?], Memory::HBM>'}])
def test_kernel_params_refuses_what_launch_cannot_pass(awk, change):
    with pytest.raises(ValueError):
        kernel_params(awk, [vx_param('x', '&Tensor<f32, [?], Memory::HBM>') | change])


def test_kernel_params_takes_a_rank_2_tensor(awk):
    p = vx_param('out', '&mut Tensor<f32, [?, ?], Memory::HBM>') | {'rank': 2, 'words': 7}
    assert kernel_params(awk, [p])[0]['rank'] == 2


def test_kernel_params_takes_an_fp8_tile_tensor(awk):
    # A lane matmul's first tile in HBM (Vx #3694): e4m3 codes, [tiles, 16, 256] (gpu/spawn/moe_mma/fp8_moe_vxmm16_down_at).
    p = vx_param('down', '&Tensor<f8e4m3, [?, 16, 256], Memory::HBM>') | {'rank': 3, 'words': 9}
    assert [(q['element'], q['rank']) for q in kernel_params(awk, [p])] == [('f8e4m3', 3)]


def test_kernel_params_takes_a_rank_3_tensor(awk):
    p = vx_param('out', '&mut Tensor<f32, [?, ?, ?], Memory::HBM>') | {'rank': 3, 'words': 9}
    assert kernel_params(awk, [p])[0]['rank'] == 3


ARRIVALS = {'element': 'i32', 'elements': {'param': 'heads'}, 'kind': 'arrivals', 'name': 'arrivals', 'rank': 1,
            'words': 5, 'zero_before_first_launch': True}


def test_kernel_params_takes_the_arrival_count_last(awk):
    ps = kernel_params(awk, [vx_param('heads', 'i32'), ARRIVALS])
    assert ps[1] == {'name': 'arrivals', 'kind': 'arrivals', 'element': 'i32', 'rank': 1, 'elements': {'param': 'heads'}}


@pytest.mark.parametrize('params', [[ARRIVALS, vx_param('heads', 'i32')], [ARRIVALS | {'zero_before_first_launch': False}],
                                    [ARRIVALS | {'rank': 2, 'words': 7}]])
def test_kernel_params_refuses_an_arrival_count_launch_cannot_pass(awk, params):
    with pytest.raises(ValueError):
        kernel_params(awk, params)


def test_rank_2_descriptor_is_seven_words(awk):
    # out: a rank-2 descriptor (pointer, aligned pointer, offset, 2 sizes, 2 strides), then n.
    ptx = ('.visible .entry K(\n\t.param .u64 .ptr .align 1 K_param_0,\n\t.param .u64 .ptr .align 1 K_param_1,\n'
           + ''.join(f'\t.param .u64 K_param_{i},\n' for i in range(2, 7)) + '\t.param .u32 K_param_7\n)\n{\n'
           '\tld.param.b64 \t%rd4, [K_param_1];\n\tcvta.to.global.u64 \t%rd1, %rd4;\n'
           '\tst.global.b32 \t[%rd1], %r9;\n\tret;\n}\n')
    out = vx_param('out', '&mut Tensor<f32, [?, ?], Memory::HBM>') | {'rank': 2, 'words': 7}
    check(awk, ptx, [out, vx_param('n', 'i32')])
    with pytest.raises(ValueError, match='do not match'):
        check(awk, ptx, params('out: mut f32[?], n: i32'))


def test_ptxas_checks_the_device_arch(awk):
    target = lambda ptx_arch, requested='', variant='': spawn(awk, 'target', PTX_ARCH=ptx_arch, REQ=requested,
                                                              VARIANT=variant).strip()
    assert target('sm_80') == 'sm_80'
    assert target('sm_80', 'sm_90') == 'sm_90'
    with pytest.raises(ValueError, match='older than'):
        target('sm_90', 'sm_80')
    with pytest.raises(ValueError, match='look like sm_90'):
        target('sm_80', '90')
    assert target('sm_90a') == 'sm_90a'
    with pytest.raises(ValueError, match='only for sm_90a'):
        target('sm_90a', 'sm_90')
    # A variant newer than the device (sm_90 on an A100 pod) is checked for itself.
    assert target('sm_90', 'sm_80', '-') == 'sm_90'


def test_machine_chip(awk, tmp_path):
    assert spawn(awk, 'chip', HERE / 'machine.vx') == ''
    (tmp_path / 'h100.vx').write_text((HERE / 'machine.vx').read_text().replace('arch: nvptx64,', 'arch: nvptx64,\n  chip: sm_90a,'))
    assert spawn(awk, 'chip', tmp_path / 'h100.vx').strip() == 'sm_90a'


def test_add_ptx_matches_manifest(awk):
    ps = check(awk, ADD_PTX, params('out: mut f32[?], a: f32[?], b: f32[?], n: i32'))
    assert [(p['name'], p.get('align')) for p in ps] == [('out', 1), ('a', 1), ('b', 1), ('n', None)]


def test_a_row_base_plus_row_times_stride_is_traced(awk):
    # A rank-2 write out[row][col]: the address is the addend of a mad, not a factor. a's base as a mad's factor
    # does not make a store through the product a store to a.
    ptx = ADD_PTX.replace('\tadd.s64 \t%rd10, %rd1, %rd7;\n\tst.global.b32 \t[%rd10], %r9;\n',
                          '\tmad.lo.s64 \t%rd10, %rd7, %rd11, %rd1;\n\tst.global.b32 \t[%rd10], %r9;\n'
                          '\tmad.lo.s64 \t%rd12, %rd2, %rd13, %rd14;\n\tst.global.b32 \t[%rd12], %r9;\n')
    check(awk, ptx, params('out: mut f32[?], a: f32[?], b: f32[?], n: i32'))


def test_an_fp8_tensor_may_be_loaded_in_words(awk):
    # ADD_PTX loads a with ld.global.b32: four e4m3 codes (or two f16) a word, as a tile's 16-byte loads do.
    check(awk, ADD_PTX, params('out: mut f32[?], a: f8e4m3[?], b: f32[?], n: i32'))
    check(awk, ADD_PTX, params('out: mut f32[?], a: f16[?], b: f32[?], n: i32'))
    with pytest.raises(ValueError, match='bits wide'):
        check(awk, ADD_PTX, params('out: mut f32[?], a: u8[?], b: f32[?], n: i32'))


def test_an_i64_tensor_may_be_loaded_in_32_bit_halves(awk):
    ptx = ADD_PTX.replace('\tld.global.b32 \t%r7, [%rd8];', '\tld.global.b32 \t%r7, [%rd8];\n\tld.global.b32 \t%r6, [%rd8+4];')
    check(awk, ptx, params('out: mut f32[?], a: i64[?], b: f32[?], n: i32'))
    with pytest.raises(ValueError, match='bits wide'):
        check(awk, ptx, params('out: mut f32[?], a: u16[?], b: f32[?], n: i32'))


@pytest.mark.parametrize('text', [
    'n: i32, out: mut f32[?], a: f32[?], b: f32[?]',   # scalar in the wrong slot
    'out: mut f32[?], a: f32[?], b: f32[?], n: i64',   # scalar width
    'a: f32[?], out: mut f32[?], b: f32[?], n: i32',   # tensors swapped: stores land on a
    'out: mut f32[?], a: f32[?], b: f32[?]',          # missing parameter
    'out: mut f32[?], a: u16[?], b: f32[?], n: i32',   # element width
])
def test_add_ptx_rejects_wrong_manifest(awk, text):
    with pytest.raises(ValueError):
        check(awk, ADD_PTX, params(text))


def test_dynamic_shared_bytes_must_match_the_ptx(awk):
    """Vx #1984 (PR #1995): an .extern .shared array exactly when the manifest gives a size."""
    add = params('out: mut f32[?], a: f32[?], b: f32[?], n: i32')
    extern = ADD_PTX.replace('.visible .entry K(', '.extern .shared .align 16 .b8 __dynamic_shmem__0[];\n.visible .entry K(')
    check(awk, extern, add, dynamic_shared_bytes=163840)
    check(awk, ADD_PTX, add, dynamic_shared_bytes=0)
    check(awk, ADD_PTX, add)
    with pytest.raises(ValueError, match='has no .extern .shared'):
        check(awk, ADD_PTX, add, dynamic_shared_bytes=4096)
    with pytest.raises(ValueError, match='declares .extern .shared'):
        check(awk, extern, add, dynamic_shared_bytes=0)
    with pytest.raises(ValueError, match='nonnegative integer'):
        check(awk, ADD_PTX, add, dynamic_shared_bytes=-1)


def test_a_kernel_that_says_it_waits_must_wait(awk):
    add = params('out: mut f32[?], a: f32[?], b: f32[?], n: i32')
    with pytest.raises(ValueError, match='griddepcontrol.wait'):
        check(awk, ADD_PTX, add, waits_for_earlier_kernels=True)
    check(awk, ADD_PTX.replace('\tret;', '\tgriddepcontrol.wait;\n\tret;'), add, waits_for_earlier_kernels=True)


def test_set_maxnreg_puts_the_budget_after_the_entry_parameters(awk, tmp_path):
    ptx = '.version 8.0\n.target sm_90\n.visible .entry K(\n\t.param .u64 K_param_0\n)\n{\n\tret;\n}\n'
    (tmp_path / 'k.ptx').write_text(ptx)
    out = spawn(awk, 'maxnreg', tmp_path / 'k.ptx', ENTRY='K', N=96)
    assert out == ptx.replace(')\n{', ')\n.maxnreg 96\n{')
    (tmp_path / 'out.ptx').write_text(out)
    for path, entry, n in ((tmp_path / 'k.ptx', 'J', 96), (tmp_path / 'out.ptx', 'K', 96), (tmp_path / 'k.ptx', 'K', 8),
                           (tmp_path / 'k.ptx', 'K', 256)):
        with pytest.raises(ValueError):
            spawn(awk, 'maxnreg', path, ENTRY=entry, N=n)


def test_raise_ptx_version_changes_only_the_header(awk, tmp_path):
    ptx = '//\n.version 8.0\n.target sm_90a\n.address_size 64\n\tfence.proxy.tensormap::generic.acquire.sys [%rd1], 128;\n'
    (tmp_path / 'k.ptx').write_text(ptx)
    assert spawn(awk, 'version', tmp_path / 'k.ptx').strip() == '8.0'
    assert spawn(awk, 'raise', tmp_path / 'k.ptx', VERSION='8.3') == ptx.replace('.version 8.0', '.version 8.3')
    assert spawn(awk, 'raise', tmp_path / 'k.ptx', VERSION='8.0') == ptx
    for bad in ('7.8', '8', 'x'):
        with pytest.raises(ValueError):
            spawn(awk, 'raise', tmp_path / 'k.ptx', VERSION=bad)
    (tmp_path / 'none.ptx').write_text('.target sm_90a\n')
    with pytest.raises(ValueError):
        spawn(awk, 'raise', tmp_path / 'none.ptx', VERSION='8.3')


def test_rename_renames_only_the_entry(awk, tmp_path):
    source = 'fn helper() {}\npub extern fn glm_vx_spawn_k(x: i32) -> void {}\npub fn glm_vx_spawn_k2() {}\n'
    (tmp_path / 'k.vx').write_text(source)
    assert spawn(awk, 'rename', tmp_path / 'k.vx', SUFFIX='_ref') == source.replace('glm_vx_spawn_k(', 'glm_vx_spawn_k_ref(')
    assert spawn(awk, 'rename', tmp_path / 'k.vx', SUFFIX='-') == source
    (tmp_path / 'none.vx').write_text('fn helper() {}\n')
    with pytest.raises(ValueError, match='no `pub extern fn'):
        spawn(awk, 'rename', tmp_path / 'none.vx', SUFFIX='_ref')


def test_directives_and_variants(awk, tmp_path):
    (tmp_path / 'k.vx').write_text('// spawn-include: device.vx\n// spawn-vxc: -fweak-relaxed-atomics\n// spawn-maxnreg: 96\n'
                                   '// spawn-variant: - fp8_cvt_sm90.vx machine-sm90.vx\n// spawn-variant: _ref fp8_cvt_ref.vx\n')
    assert spawn(awk, 'directives', tmp_path / 'k.vx', VARIANT='-').splitlines() == [
        'include device.vx', 'flag -fweak-relaxed-atomics', 'maxnreg 96', 'vinclude fp8_cvt_sm90.vx', 'vmachine machine-sm90.vx']
    assert spawn(awk, 'directives', tmp_path / 'k.vx', VARIANT='_ref').splitlines()[-1] == 'vinclude fp8_cvt_ref.vx'
    with pytest.raises(ValueError, match='no `// spawn-variant: _nope'):
        spawn(awk, 'directives', tmp_path / 'k.vx', VARIANT='_nope')


def test_same_kernel_ignores_the_entry_name_and_labels(awk, tmp_path):
    a = '//\n.visible .entry A(\n\t.param .u64 A_param_0\n)\n{\n$L__BB0_1:\n\tbra $L__BB0_1;\n}\n'
    (tmp_path / 'a.ptx').write_text(a)
    (tmp_path / 'b.ptx').write_text(a.replace('A', 'Bee').replace('BB0_1', 'BB7_1'))
    (tmp_path / 'c.ptx').write_text(a.replace('bra', 'ret; bra'))
    spawn(awk, 'same', tmp_path / 'a.ptx', tmp_path / 'b.ptx')
    with pytest.raises(ValueError):
        spawn(awk, 'same', tmp_path / 'a.ptx', tmp_path / 'c.ptx')


def test_extern_names_must_be_the_kernels(awk, tmp_path):
    (tmp_path / 'k.vx').write_text('pub extern fn K(out: &mut Tensor<f32, [?], Memory::HBM>,\n    n: i32) -> void {}\n')
    spawn(awk, 'extern', tmp_path / 'k.vx', ENTRY='K', NAMES='out n')
    with pytest.raises(ValueError, match='but the kernel uses'):
        spawn(awk, 'extern', tmp_path / 'k.vx', ENTRY='K', NAMES='out')
    (tmp_path / 'p.vx').write_text('pub fn K(n: i32) -> void {}\n')
    with pytest.raises(ValueError, match='pub extern fn K'):
        spawn(awk, 'extern', tmp_path / 'p.vx', ENTRY='K', NAMES='n')


VXC = os.environ.get('VXC')
needs_vxc = pytest.mark.skipif(not VXC or not shutil.which(VXC), reason='set VXC to a vxc with --emit-ptx')
VARIANT = re.compile(r'^//\s*spawn-variant:\s*(\S+)\s+(\S+)(?:\s+(\S+))?\s*$', re.M)


def run_build(source, output, variant=None, *extra, env=None):
    return subprocess.run(['bash', str(BUILD), '--source', str(source), '--machine', str(HERE / 'machine.vx'),
                           '--output', str(output), *(['--variant', variant] if variant else []), *extra],
                          text=True, capture_output=True, env=env)


@needs_vxc
def test_builds_add_from_vx(tmp_path):
    out = tmp_path / 'add.ptx'
    result = run_build(HERE / 'add.vx', out)
    assert result.returncode == 0, result.stderr
    assert '.entry glm_vx_spawn_add(' in out.read_text()
    assert [p['name'] for p in json.loads(out.with_suffix('.json').read_text())['params']] == ['out', 'a', 'b', 'n']


@needs_vxc
def test_a_kernel_that_waits_for_earlier_kernels_says_so(tmp_path):
    """Vx PR #3675: with VX_GPU_PDL=1 a kernel for sm_90a waits (griddepcontrol.wait) for the kernel before it, and
    our manifest carries vxc's waits_for_earlier_kernels, which gpu/spawn/launch.py reads to start it early
    (GLM_VX_PDL=1). Without VX_GPU_PDL it neither waits nor says so. Skipped for a vxc before #3675."""
    machine = tmp_path / 'machine.vx'
    machine.write_text(re.sub(r'(arch: nvptx64,\n)', r'\1  chip: sm_90a,\n', (HERE / 'machine.vx').read_text()))
    got = {}
    for pdl in ('', '1'):
        out = tmp_path / f'add{pdl}.ptx'
        env = {k: v for k, v in os.environ.items() if k != 'VX_GPU_PDL'} | ({'VX_GPU_PDL': pdl} if pdl else {})
        result = subprocess.run(['bash', str(BUILD), '--source', str(HERE / 'add.vx'), '--machine', str(machine),
                                 '--output', str(out)], text=True, capture_output=True, env=env)
        assert result.returncode == 0, result.stderr
        got[pdl] = ('griddepcontrol.wait' in out.read_text(),
                    json.loads(out.with_suffix('.json').read_text()).get('waits_for_earlier_kernels', False))
    if got['1'] == (False, False):
        pytest.skip('this vxc predates Vx PR #3675 (VX_GPU_PDL)')
    assert got == {'': (False, False), '1': (True, True)}


@needs_vxc
@pytest.mark.parametrize('kernel,first,second,message', [
    ('add', 'out', 'a', 'mut'),
    ('int4_matvec', 'packed', 'scales', 'bits wide'),
    ('fp8_matvec', 'weight', 'scales', 'bits wide'),
])
def test_check_catches_a_manifest_out_of_place(tmp_path, kernel, first, second, message):
    """The PTX check is independent of vxc's manifest: swap two of its entries and it refuses."""
    out = tmp_path / f'{kernel}.ptx'
    result = run_build(HERE / f'{kernel}.vx', out)
    assert result.returncode == 0, result.stderr
    manifest = json.loads(out.with_suffix('.json').read_text())
    ps = manifest['vx_params']
    i, j = [p['name'] for p in ps].index(first), [p['name'] for p in ps].index(second)
    swapped = list(ps)
    swapped[i], swapped[j] = ps[j], ps[i]
    (tmp_path / 'swapped.json').write_text(json.dumps({'kernels': [{'name': manifest['entry'], 'params': swapped}],
                                                       'target': manifest['arch']}))
    with pytest.raises(ValueError, match=message):
        spawn(['awk'], 'check', tmp_path / 'swapped.json', out, ARCH=manifest['arch'])


@needs_vxc
def test_refuses_two_kernels_in_one_file(tmp_path):
    source = (HERE / 'copy.vx').read_text()
    second = source[source.index('pub extern fn'):].replace('glm_vx_spawn_copy', 'glm_vx_spawn_copy_again')
    (tmp_path / 'copy.vx').write_text(source + '\n' + second)
    shutil.copy(HERE / 'device.vx', tmp_path)
    result = run_build(tmp_path / 'copy.vx', tmp_path / 'k.ptx')
    assert result.returncode == 1 and 'one GPU kernel per file' in result.stderr, result.stderr
    assert not (tmp_path / 'k.ptx').exists() and not (tmp_path / 'k.json').exists()


@needs_vxc
def test_every_kernel_has_a_launch_shape_that_launch_reads(tmp_path):
    from gpu.spawn.launch import launch_size
    for source in sorted(HERE.glob('*.vx')):
        text = source.read_text()
        if not re.search(r'^pub extern fn glm_vx_spawn_', text, re.M):
            continue  # machine*.vx, device.vx and the variant includes, as build.sh skips them
        for variant in [v[1] for v in VARIANT.finditer(text)] or [None]:
            out = tmp_path / f'{source.stem}{variant or ""}.ptx'
            result = run_build(source, out, variant)
            assert result.returncode == 0, result.stderr
            manifest = json.loads(out.with_suffix('.json').read_text())
            launch = manifest['launch']
            assert launch, (source.stem, variant)
            # 128: heads / 16 >= 1, and fp8_matvec_cols_cvt's cols / 128 (a block a 128 column block).
            values = {p['name']: 128 for p in manifest['params'] if p['kind'] == 'scalar'}
            for size in launch['grid'] + [launch['block']]:
                assert launch_size(size, values) >= 1, (source.stem, variant, size)


@needs_vxc
def test_a_variant_renames_the_entry_and_takes_its_include_and_machine(tmp_path):
    # glm-vx #38: fp8_matvec_cvt_tiles builds as sm_90 (Hopper's conversion) and as _ref (sm_80, integers).
    source = HERE / 'fp8_matvec_cvt_tiles.vx'
    for variant, entry, target in (('-', 'glm_vx_spawn_fp8_matvec_cvt_tiles', 'sm_90'),
                                   ('_ref', 'glm_vx_spawn_fp8_matvec_cvt_tiles_ref', 'sm_80')):
        out = tmp_path / f'v{variant}.ptx'
        result = run_build(source, out, variant)
        assert result.returncode == 0, result.stderr
        ptx = out.read_text()
        assert f'.entry {entry}(' in ptx and re.search(rf'^\.target {target}\b', ptx, re.M)
        assert ('cvt.rn.f16x2.e4m3x2' in ptx) == (target == 'sm_90')
    assert run_build(source, tmp_path / 'x.ptx', '_nope').returncode != 0


@needs_vxc
def test_spawn_maxnreg_gives_the_entry_a_register_budget(tmp_path):
    """fp8_matvec_cvt_tiles' `// spawn-maxnreg: 96` reaches the PTX and the manifest, in each variant;
    without the line there is no .maxnreg (glm-vx #38)."""
    source = (HERE / 'fp8_matvec_cvt_tiles.vx').read_text()
    assert re.search(r'^// spawn-maxnreg: 96\b', source, re.M)
    for f in ('device.vx', 'fp8_cvt_sm90.vx', 'fp8_cvt_ref.vx', 'machine-sm90.vx'):
        shutil.copy(HERE / f, tmp_path)
    (tmp_path / 'with.vx').write_text(source)
    (tmp_path / 'without.vx').write_text(re.sub(r'^// spawn-maxnreg:.*\n', '', source, flags=re.M))
    for name, variant, budget in (('with', '-', 96), ('with', '_ref', 96), ('without', '-', None)):
        out = tmp_path / f'{name}{variant}.ptx'
        result = run_build(tmp_path / f'{name}.vx', out, variant)
        assert result.returncode == 0, result.stderr
        assert re.findall(r'^\.maxnreg (\d+)$', out.read_text(), re.M) == ([str(budget)] if budget else [])
        assert json.loads(out.with_suffix('.json').read_text())['maxnreg'] == budget


@needs_vxc
def test_spawn_vxc_passes_a_feature_flag(tmp_path):
    """topk_radix's `// spawn-vxc: -fweak-relaxed-atomics` keeps its atomics relaxed: no fence after
    the shared-memory counts. Only the arrival's fences, before and after its atomic, remain."""
    source = (HERE / 'topk_radix.vx').read_text()
    assert '// spawn-vxc: -fweak-relaxed-atomics' in source
    shutil.copy(HERE / 'device.vx', tmp_path)
    fenced = {}
    for name, text in (('weak', source), ('default', source.replace('// spawn-vxc: -fweak-relaxed-atomics\n', ''))):
        (tmp_path / f'{name}.vx').write_text(text)
        result = run_build(tmp_path / f'{name}.vx', tmp_path / f'{name}.ptx')
        assert result.returncode == 0, result.stderr
        ptx = (tmp_path / f'{name}.ptx').read_text()
        fenced[name] = ptx.count('fence.')
        assert json.loads((tmp_path / f'{name}.json').read_text())['vxc_flags'] == (['-fweak-relaxed-atomics'] if name == 'weak' else [])
    shared = (tmp_path / 'weak.ptx').read_text().split('atom.shared.add.u32')[1].split('\n')[1]
    assert 'fence' not in shared
    assert fenced['weak'] == 2 and fenced['default'] > fenced['weak'], fenced


@needs_vxc
def test_ptx_version_and_ptxas_log(tmp_path):
    """--ptx-version raises the header and records vxc's; with ptxas the manifest carries its log, which
    spawn.awk's ptxas_summary (gpu/spawn/fp8_gemm/build.sh) reads."""
    ptxas = os.environ.get('PTXAS') or shutil.which('ptxas')
    machine = tmp_path / 'machine.vx'
    machine.write_text(re.sub(r'(arch: nvptx64,\n)', r'\1  chip: sm_90a,\n', (HERE / 'machine.vx').read_text()))
    out = tmp_path / 'add.ptx'
    extra = ['--ptx-version', '8.4'] + (['--ptxas', ptxas] if ptxas else [])
    result = subprocess.run(['bash', str(BUILD), '--source', str(HERE / 'add.vx'), '--machine', str(machine),
                             '--output', str(out), *extra], text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    manifest = json.loads(out.with_suffix('.json').read_text())
    assert re.search(r'^\.version 8\.4$', out.read_text(), re.M)
    assert manifest['ptx_version']['raised_to'] == '8.4' and manifest['ptx_version']['vxc'] != '8.4'
    if ptxas:
        assert manifest['assembly_validated'] and manifest['ptxas_arch'] == 'sm_90a'
        assert 'registers' in spawn(['awk'], 'ptxas_summary', out.with_suffix('.json'))


DISPATCH = os.environ.get('VX_DISPATCH_LIB')
needs_dispatch = pytest.mark.skipif(not (VXC and DISPATCH and shutil.which('llvm-config')),
                                    reason='set VXC, VX_DISPATCH_LIB and put llvm-config on PATH')


def run_library(source, output):
    return run_build(source, output, None, '--library', str(output.with_name('lib' + output.stem + '.so')))


@needs_dispatch
def test_library_carries_the_checked_kernel(tmp_path):
    result = run_library(HERE / 'add.vx', tmp_path / 'add.ptx')
    assert result.returncode == 0, result.stderr
    manifest = json.loads((tmp_path / 'add.json').read_text())
    assert manifest['library'] == 'libadd.so' and (tmp_path / 'libadd.so').exists()
    assert manifest['launch'] == {'block': 256, 'grid': [{'computed': '((n - 1) / 256) + 1'}], 'grid_loops': True}


@needs_dispatch
def test_library_refuses_a_parameter_the_kernel_does_not_use(tmp_path):
    # The pub fn would take `unused`, the kernel would not: the C call would not line up.
    source = (HERE / 'copy.vx').read_text().replace(', n: i32)', ', n: i32, unused: i32)')
    assert 'unused: i32' in source
    (tmp_path / 'copy.vx').write_text(source)
    shutil.copy(HERE / 'device.vx', tmp_path)
    result = run_library(tmp_path / 'copy.vx', tmp_path / 'copy.ptx')
    assert result.returncode == 1 and 'but the kernel uses' in result.stderr, result.stderr
