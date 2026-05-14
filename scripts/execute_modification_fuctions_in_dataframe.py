import pandas as pd
from scripts.actions_of_actualizations import (processar_alteracao, 
                                       processar_nova_norma, 
                                       processar_prorrogacao, 
                                       processar_republicacao, 
                                       processar_retificacao, 
                                       processar_revogacao
                                        )
# mapa de nomes → funções

_FUNCS = {
    "processar_nova_norma": processar_nova_norma,
    "processar_alteracao": processar_alteracao,
    "processar_revogacao": processar_revogacao,
    "processar_retificacao": processar_retificacao,
    "processar_prorrogacao": processar_prorrogacao,
    "processar_republicacao": processar_republicacao,
}

def anexar_modificacao_por_funcao(
    df: pd.DataFrame,
    func_name: str,                        # ex.: "processar_alteracao"
    col_title: str = "title",
    col_content: str = "content",
    col_texto_vig: str = "texto_vigente_anterior",  # usado quando a função aceita (modo "patch")
    out_col: str = "modificacao",
):
    """
    Aplica a função escolhida (por nome) em cada linha.
    - Se a função aceita 'texto_vigente_anterior' e a célula estiver vazia/None, ela opera em modo 'instrucoes'.
    - Resultado (dict) vai em `out_col`.
    """
    if func_name not in _FUNCS:
        raise ValueError(f"Função desconhecida: {func_name}")
    fn = _FUNCS[func_name]

    def _proc(row):
        try:
            titulo = row.get(col_title, "") or ""
            conteudo = row.get(col_content, "") or ""
            # tenta passar texto_vigente_anterior se a função aceitar
            try:
                texto_vig = row.get(col_texto_vig, None) if col_texto_vig in row else None
                return fn(titulo, conteudo, texto_vig)  # funções com 3 args
            except TypeError:
                return fn(titulo, conteudo)             # ex.: nova_norma sem vigência
        except Exception as e:
            return {"erro": str(e), "func": func_name}

    df2 = df.copy()
    df2[out_col] = df2.apply(_proc, axis=1)
    return df2
