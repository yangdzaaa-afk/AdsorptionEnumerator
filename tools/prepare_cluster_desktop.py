"""Stage an Xft-enabled Tk in the application's private desktop runtime.

The installed scientific Python and shared Tcl/Tk remain unchanged. Supply an
already verified, unpacked conda Tk package; this tool does not download it.
Validate the staged GUI before creating desktop-runtime/validated.json.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--tk-directory', type=Path, required=True)
    parser.add_argument('--source-prefix', type=Path, required=True)
    parser.add_argument('--destination', type=Path)
    parser.add_argument('--patchelf', type=Path, required=True)
    parser.add_argument('--tk-package-sha256')
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = (args.destination or root/'.backends/desktop-runtime').resolve()
    if root not in output.parents or output.exists():
        parser.error('destination must be a new private directory inside the application root')
    package = args.tk_directory.resolve()
    libraries = [package/'lib/libtcl8.6.so', package/'lib/libtk8.6.so']
    if not all(path.is_file() for path in libraries):
        parser.error('the supplied package must contain Tcl/Tk 8.6 shared libraries')
    if b'XftFontOpenPattern' not in libraries[1].read_bytes():
        parser.error('the supplied Tk is not an Xft-enabled build')
    extensions = list(args.source_prefix.glob('lib/python3.12/lib-dynload/_tkinter*.so'))
    if len(extensions) != 1:
        parser.error('source-prefix must identify one installed Python 3.12 tkinter extension')
    output.mkdir(parents=True)
    (output/'lib').mkdir()
    (output/'python').mkdir()
    records = []

    def copy(source, destination):
        shutil.copy2(source, destination)
        records.append({'source': str(source), 'source_sha256': digest(source),
                        'file': str(destination.relative_to(output)), 'sha256': digest(destination)})

    for source in libraries:
        destination = output/'lib'/source.name
        copy(source, destination)
        subprocess.run([str(args.patchelf), '--set-rpath', '$ORIGIN:'+str(args.source_prefix/'lib'), str(destination)], check=True)
        records[-1]['sha256'] = digest(destination)
        records[-1]['adaptation'] = 'private RUNPATH; shared source unchanged'
    for folder in ('tcl8.6', 'tk8.6', 'tcl8'):
        if (package/'lib'/folder).is_dir():
            shutil.copytree(package/'lib'/folder, output/'lib'/folder)
    # Add Xft for Chinese text and Xcursor for TkDND without replacing libc,
    # libstdc++ or any scientific Python package.
    for name in ('libXft.so.2', 'libXcursor.so.1'):
        library = Path('/usr/lib64')/name
        if not library.is_file():
            parser.error('the site desktop library is missing: '+name)
        copy(library.resolve(), output/'lib'/name)
    extension = output/'python'/extensions[0].name
    copy(extensions[0], extension)
    subprocess.run([str(args.patchelf), '--set-rpath', '$ORIGIN/../lib:'+str(args.source_prefix/'lib'), str(extension)], check=True)
    records[-1]['sha256'] = digest(extension)
    records[-1]['adaptation'] = 'private tkinter RUNPATH; installed extension unchanged'
    licenses = package/'info/licenses'
    if licenses.is_dir():
        shutil.copytree(licenses, output/'licenses')
    files = {str(path.relative_to(output)): digest(path) for path in output.rglob('*') if path.is_file()}
    manifest = {'version': 'private-xft-tk-runtime-1', 'files': files, 'adapted_libraries': records,
                'declared_package_sha256': args.tk_package_sha256, 'validated': False,
                'activation': 'requires a successful GUI probe and validated.json'}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps({'runtime': str(output), 'files': len(files), 'validated': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
