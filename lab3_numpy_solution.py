"""CSC350 Lab 3: NumPy solutions (complete)"""
import numpy as np
print("NumPy version:", np.__version__)


print("\n=== Task 1 ===")
# 1a. Weekly temperatures array; print it, dtype, shape, size.
temps = np.array([31, 28, 35, 30, 33, 29, 36])
print(temps)
print("dtype:", temps.dtype)
print("shape:", temps.shape)
print("size:", temps.size)

# 1b. Numbers 1 to 12 as a 3 x 4 table.
months = np.arange(1, 13).reshape(3, 4)
print(months)
print("shape:", months.shape)

# 1c. Five zeros and a 2 x 3 array of ones.
print(np.zeros(5))
print(np.ones((2, 3)))

# 1d. Seed 42 generator and 10 dice rolls.
rng = np.random.default_rng(42)
dice = rng.integers(1, 7, size=10)
print(dice)


print("\n=== Task 2 ===")
# 2a. First and last temperature.
print(temps[0])
print(temps[-1])

# 2b. Weekend temperatures (last two days).
print(temps[-2:])

# 2c. Temperatures in reverse order.
print(temps[::-1])

# 2d. Hot days (above 32), how many, and their average, without loops.
hot = temps[temps > 32]
print(hot)
print("count:", hot.size)
print("average:", hot.mean())

# 2e. Temperatures from 29 to 33, both included.
print(temps[(temps >= 29) & (temps <= 33)])

# 2f. Label each day Hot (33 or more) or OK.
print(np.where(temps >= 33, "Hot", "OK"))


print("\n=== Task 3 ===")
# setup. Given data: student names and a 5 x 4 marks table (rows = students, columns = subjects).
names = np.array(["Ali", "Sara", "Usman", "Hina", "Bilal"])
marks = np.array([[78, 85, 62, 90],
                  [92, 88, 95, 79],
                  [45, 60, 48, 70],
                  [88, 94, 91, 85],
                  [65, 42, 75, 58]])
print(marks)

# 3a. Shape of marks.
print(marks.shape)

# 3b. Usman's marks (a row) and all marks of subject 3 (a column).
print(marks[2])
print(marks[:, 2])

# 3c. Average of each subject and of each student.
print("per subject:", marks.mean(axis=0))
print("per student:", marks.mean(axis=1))

# 3d. Name of the student with the highest average.
avg = marks.mean(axis=1)
print(names[avg.argmax()])

# 3e. Weighted total of each student, rounded to 1 decimal.
weights = np.array([0.3, 0.3, 0.2, 0.2])
print((marks * weights).sum(axis=1).round(1))

# 3f. Add 5 grace marks, cap at 100, print the new table.
new_marks = np.clip(marks + 5, 0, 100)
print(new_marks)

# 3g. Number of failures (below 50) in each subject.
print((marks < 50).sum(axis=0))


print("\n=== Task 4 ===")
# setup. Given data: a 5 x 5 grayscale image (0 = black, 255 = white).
img = np.array([[ 10,  10, 200,  10,  10],
                [ 10,  10, 220,  10,  10],
                [210, 230, 250, 230, 210],
                [ 10,  10, 220,  10,  10],
                [ 10,  10, 200,  10,  10]])
print(img)

# 4a. Shape, darkest and brightest value.
print(img.shape)
print(img.min())
print(img.max())

# 4b. Inverted image.
print(255 - img)

# 4c. Black-and-white version (1 if pixel above 128, else 0).
bw = (img > 128).astype(int)
print(bw)

# 4d. Row 2 normalised to the range 0 to 1, rounded to 2 decimals.
row = img[2]
norm = (row - row.min()) / (row.max() - row.min())
print(norm.round(2))

# 4e. 3 x 3 centre of the image (crop).
print(img[1:4, 1:4])
