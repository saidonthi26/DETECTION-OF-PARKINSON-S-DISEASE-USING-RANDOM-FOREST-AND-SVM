import mysql.connector
from datetime import datetime

conn = mysql.connector.connect(
    host="localhost",
    user="root",
    password="Donthi@2652",
    database="parkinsons_db"
)

cursor = conn.cursor()
cursor.execute("SELECT * FROM predictions")
rows = cursor.fetchall()
print(rows)



