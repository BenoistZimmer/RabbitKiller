"""Quick script to check what columns exist in the database."""
import sqlite3

db_path = r"D:\Tmp\RabitKillerDB\NDI_bias_correction.sqlite"
conn = sqlite3.connect(db_path)

# Get column names
cursor = conn.cursor()
cursor.execute("SELECT * FROM plate_tests_data LIMIT 1")
columns = [description[0] for description in cursor.description]

print("Database columns:")
print("=" * 70)
for i, col in enumerate(columns, 1):
    print(f"{i:3d}. {col}")

print(f"\nTotal columns: {len(columns)}")

# Show a sample row
cursor.execute("SELECT * FROM plate_tests_data LIMIT 1")
row = cursor.fetchone()
print("\nSample values:")
print("=" * 70)
for col, val in zip(columns, row):
    if 'raw' in col.lower() or 'rot' in col.lower():
        print(f"{col}: {val}")

conn.close()
