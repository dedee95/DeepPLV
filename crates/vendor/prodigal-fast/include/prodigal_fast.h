/* prodigal-fast C ABI (libprodigal_fast.so). GPL-3.0-or-later.
 * A native reimplementation of Prodigal v2.6.3 (Hyatt et al. 2010). */
#ifndef PRODIGAL_FAST_H
#define PRODIGAL_FAST_H
#ifdef __cplusplus
extern "C" {
#endif
/* "prodigal-fast <ver> (Prodigal 2.6.3)" */
const char *prodigal_fast_version(void);
/* Run the Prodigal-compatible command line in-process; argv[0] = program
 * name. Returns the exit status (fatal input errors exit the process with
 * Prodigal's exit codes, exactly like the CLI). */
int prodigal_fast_main(int argc, const char *const *argv);
/* 0 = scalar, 1 = AVX2, 2 = AVX-512 (runtime CPUID dispatch) */
int prodigal_fast_simd_level(void);
#ifdef __cplusplus
}
#endif
#endif
