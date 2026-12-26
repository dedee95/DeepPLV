/* C ABI of libhmmer_fast.so: run hmmsearch / hmmscan / hmmpress in-process with the
 * HMMER 3.4 command-line syntax. Fatal errors print HMMER-style messages and exit the
 * process, as the command-line tools do. */
#ifndef HMMER_FAST_H
#define HMMER_FAST_H

#ifdef __cplusplus
extern "C" {
#endif

/* argv[0] selects the program: "hmmsearch", "hmmscan" or "hmmpress" (a path is allowed).
 * Returns the process exit status the command-line tool would return. */
int hmmer_fast_main(int argc, const char **argv);

/* Library version, e.g. "0.2.0". */
const char *hmmer_fast_version(void);

#ifdef __cplusplus
}
#endif

#endif /* HMMER_FAST_H */
