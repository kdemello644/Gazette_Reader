import os
from dotenv import load_dotenv
from databricks import sql
import pandas as pd

load_dotenv()

def databricks_connection():

    print("Conectando com Databricks...")

    try:
        connection = sql.connect(
            server_hostname=os.getenv('SERVER_HOSTNAME'),
            http_path=os.getenv('HTTP_PATH'),
            access_token=os.getenv('ACCESS_TOKEN')
        )
        print("Conexão estabelecida com sucesso!")
        return connection
    except Exception as e:
        print(f"Erro na conexão: {e}")
        return None

def sql_execute(query, connection):
   
    try:
        with connection.cursor() as cursor:
            cursor.execute(query)
            columns = [desc[0] for desc in cursor.description]
            data = cursor.fetchall()
            df = pd.DataFrame(data, columns=columns)
            return df
    except Exception as e:
        print(f"Erro ao executar consulta: {e}")
        return pd.DataFrame()

def get_data():
    
    connection = databricks_connection()
    if connection is None:
        return

    # Exemplo de consulta SQL
    #query = "SELECT id, texto_integral FROM unificado.tb_normas_consolidadas WHERE data_publicacao >= '2025-10-13' AND origem_dado = 'Crawler'" 
    query = "SELECT * FROM unificado.tb_normas_consolidadas WHERE data_publicacao >= '2025-10-13' AND origem_dado = 'Crawler'" 
    
    df = sql_execute(query, connection)
    
    connection.close()
    print("Conexão fechada.")

    
    if not df.empty:
        return df
    else:
        print("Nenhum dado retornado pela consulta.")    
        return None
    

    
    

