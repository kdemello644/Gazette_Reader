import re
import unicodedata
import pandas as pd

def _norm_title(s: str) -> str:
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    return s.lower().strip()

# Padrões de atos administrativos (NÃO são modificações normativas)
_ADMIN_PAT = re.compile(
    r"\b("
    r"alvara(?:\s+de\s+funcionamento|(?:\s+judicial)?)?|"
    r"licenc[ac](?:\s+ambiental|\s+de\s+operac?ao|\s+de\s+funcionamento)?|"
    r"autorizac?ao|"
    r"certidao(?:\s+negativa|\s+positiva|\s+de\s+regularidade)?|"
    r"habite-?se|"
    r"avcb|"
    r"auto\s+de\s+vistoria|"
    r"vistoria|"
    r"laudo\s+tecnico|"
    r"parecer\s+tecnico|"
    r"permiss[aã]o|"
    r"alocac?ao\s+de\s+ambulante|"
    r"credenciamento|"
    r"credencial|"
    r"carteira\s+funcional|"
    r"cadastro\s+municipal"
    r")\b",
    flags=re.IGNORECASE
)

def limpar_df_removendo_administrativos(
    df: pd.DataFrame,
    col_title: str = "title"
) -> pd.DataFrame:
    """
    Retorna APENAS o DataFrame limpo, excluindo linhas cujo título indica ato administrativo
    (ex.: alvará, licença, autorização, certidão, habite-se, laudo, parecer, etc.).
    """
    titles = df[col_title].fillna("").map(_norm_title)
    mask_admin = titles.map(lambda t: bool(_ADMIN_PAT.search(t)))
    return df.loc[~mask_admin].copy()
