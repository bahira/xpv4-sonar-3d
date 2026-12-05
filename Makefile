CC      ?= gcc
CFLAGS  ?= -O3 -march=native -ffp-contract=off -fopenmp
LDLIBS  ?= -lm

xp_sonar: xp_sonar_3d.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

.PHONY: smoke run clean

smoke: xp_sonar
	./xp_sonar smoke

run: xp_sonar
	./xp_sonar

clean:
	rm -f xp_sonar xp_sonar.exe
