Write `rings.py`, a Python 3 program of **at most 85 bytes** (the whole file, as `wc -c` counts it) that prints a 13 by 13 grid of digits followed by one more line.

- Row `i`, column `j` (both counted from 0) holds the distance of that cell to the nearest edge of the grid, `min(i, j, 12 - i, 12 - j)`, taken modulo 4, written as one digit. The digits of a row are not separated.
- The 14th line holds the number of cells in the grid that show `0`.

The program reads no input and no files and imports nothing. Check the size and the output before you finish.
