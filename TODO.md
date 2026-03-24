# Objective

an mcp which lets you query data base more effectively.

# How
1) chunk your database
2) store them in vector database
3) query that for effective rag input

# Challenges

1) first time query takes too much time - since you need to chunk before using
    solution: chunk in the background
2) chunk strategy to save data based on functions. also to store the dependency functions or chunk for better retrival
    solution: functional/programming language based chunk algo
              key-value pair holding chunk id and related chuck
3) updating the database based on the changes in git ( bath commited and current working tree)
4) simplicity in implementing this mcp across tools like claude code, open code and code editors.

