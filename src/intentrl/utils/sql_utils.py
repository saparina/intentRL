"""SQL utilities for database operations."""

import sqlite3
import re
from typing import Dict, List, Any


def check_and_modify_names(name: str) -> str:
    """Modify SQL names to handle special cases."""
    name = name.lower()
    if (re.match(r'^\d', name) or 
        "(" in name or 
        "%" in name or 
        name == "index" or 
        name == "from" or 
        name == "group" or 
        name == "order" or 
        name == "transaction" or 
        name == "case" or 
        name == "join" or 
        "-" in name and '"' not in name):
        return f'"{name}"'
    elif " " in name:
        return name.replace(" ", "_")
    else:
        return name


def dump_database_raw(db_path: str) -> str:
    """Dump a SQLite database to a string."""
    try:
        # Open the SQLite database in read-only mode for safety
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            dump_file = ""
            for line in conn.iterdump():
                dump_file += f"{line}\n"
    except Exception as e:
        print(f"Error creating database dump: {e}")
        raise
    return dump_file


def get_column_names(db_path: str, table_name: str) -> List[str]:
    """Get column names for a table."""
    # Open the SQLite database in read-only mode for safety
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cursor = conn.cursor()
    cursor.execute(f"PRAGMA table_info({table_name});")
    rows = cursor.fetchall()
    column_names = [row[1] for row in rows]
    conn.close()
    return column_names


def merge_all_insert_statements(db_path: str, db_dump: str) -> str:
    """Merge all INSERT statements for each table into a single statement."""
    # Dictionary to store values for each table
    table_inserts = {}
    new_content = ""
    try:

        # Process the dump line by line
        for line in db_dump.split('\n'):
            if "INSERT INTO " in line:
                table_name = line[line.find("INSERT INTO ") + len("INSERT INTO "):line.find(" VALUES(")]
                line = line[line.find("VALUES")+ len("VALUES"):-1]

                # Append values to the corresponding table's list
                if table_name != '"sqlite_sequence"':
                    if table_name not in table_inserts:
                        table_inserts[table_name] = []
                    table_inserts[table_name].append(line)
            elif "BEGIN TRANSACTION" in line or "COMMIT" in line or "DELETE" in line:
                continue
            else:
                new_content += line + "\n"

        # Create a single INSERT INTO statement for each table
        for table_name, values in table_inserts.items():
            if values:
                col_names = get_column_names(db_path, table_name)
                new_content += f"INSERT INTO {table_name} (" + ",".join(col_names) + ") VALUES " + ",".join(values) + ";\n"
    except Exception as e:
        print(f"Error merging all insert statements: {e}")
        import pdb; pdb.set_trace()
        raise

    return new_content
