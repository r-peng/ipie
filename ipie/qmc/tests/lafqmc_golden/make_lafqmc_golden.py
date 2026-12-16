"""Regenerate the FB0 golden data for the LAFQMC rewrite.

Run from the repository root, on the code the data should pin (f0eda69):

    python ipie/qmc/tests/lafqmc_golden/make_lafqmc_golden.py            # all cases
    python ipie/qmc/tests/lafqmc_golden/make_lafqmc_golden.py chol_hybrid_21 hubbard_21
    python ipie/qmc/tests/lafqmc_golden/make_lafqmc_golden.py --remake-opt-file

The optimized-gauge file opt_hybrid_21.h5 is an input of the file_* cases and is
kept as it is unless --remake-opt-file is given (the optimizer may change later;
the file pins the decomposition, not the optimizer). Every case is checked while
it is written: Lambda against its closed form, local energies against Fock space,
and each walk against a dense replay. A failed check raises and writes nothing
for that case.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE,'..','..','..','..'))
if ROOT not in sys.path:
    sys.path.insert(0,ROOT)

from ipie.qmc.tests.lafqmc_golden import golden  # noqa: E402

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('cases',nargs='*',help=f'cases to write (default: all of {", ".join(golden.CASES)})')
    parser.add_argument('--out',default=HERE,help='output directory (default: this directory)')
    parser.add_argument('--remake-opt-file',action='store_true',help=f'rebuild {golden.OPT_FILE}')
    args = parser.parse_args(argv)
    unknown = [c for c in args.cases if c not in golden.CASES]
    if unknown:
        parser.error(f'unknown cases: {unknown}')
    for name,path,out in golden.generate(args.cases or None,args.out,remake_opt_file=args.remake_opt_file):
        walks = ', '.join(f"{c}: killed {out[f'walk/{c}/killed']}" for c in golden.COMBOS)
        print(f"{name}: {out['ham/nterms']} terms, Lambda {out['ham/lambda']:.6f} "
              f"(residual {out['ham/lambda_residual']:.1e}); {walks} -> {os.path.relpath(path)}")

if __name__=='__main__':
    main()
