"""
Módulo de Mapeamento de Grupos - V12
Função de agrupamento compartilhada entre treino e predição
"""

def agrupar_simplificado(sistema):
    """
    Agrupa sistemas SIMILARES juntos
    Usado tanto no treinamento (V12) quanto na predição (V13)
    
    Args:
        sistema (str): Nome do sistema original
        
    Returns:
        str: Nome do grupo simplificado
    """
    sistema = str(sistema).strip()
    
    # GRUPO 1: SEGURANÇA & MEIO AMBIENTE (eram os que mais confundiam!)
    if any(s in sistema for s in ['Meio Ambiente', 'Segurança e Saúde', 'SASSMAQ']):
        return 'SEGURANCA_AMBIENTAL'
    
    # GRUPO 2: QUALIDADE (todos tipos)
    if 'Qualidade' in sistema or 'Calidad' in sistema:
        return 'QUALIDADE'
    
    # GRUPO 3: INTERNACIONAL (já funcionava bem)
    if any(pais in sistema for pais in ['Chile', 'Peru', 'Bolivia', 'Paraguay', 
                                         'Uruguay', 'Venezuela', 'Equador', 'Argentina']):
        return 'INTERNACIONAL'
    
    # GRUPO 4: SAÚDE (já funcionava bem)
    if 'Saúde' in sistema or 'Salud' in sistema or 'Medicina' in sistema:
        return 'SAUDE'
    
    # GRUPO 5: RESPONSABILIDADE SOCIAL
    if 'Responsabilidade Social' in sistema or 'Responsabilidad Social' in sistema:
        return 'RESPONSABILIDADE_SOCIAL'
    
    # GRUPO 6: TRANSPORTE & LOGÍSTICA
    if 'Transporte' in sistema or 'Logística' in sistema or 'Logistica' in sistema:
        return 'TRANSPORTE'
    
    # GRUPO 7: GESTÃO & GOVERNANÇA
    if any(w in sistema for w in ['Gestão', 'Governança', 'Compliance', 'Gestión']):
        return 'GESTAO'
    
    # GRUPO 8: OUTROS
    return 'OUTROS'


def converter_grupo_para_sistemas(grupo, mapeamento_reverso):
    """
    Converte um grupo simplificado de volta para lista de sistemas originais
    
    Args:
        grupo (str): Nome do grupo simplificado
        mapeamento_reverso (dict): Dicionário {grupo: [sistemas]}
        
    Returns:
        list: Lista de sistemas originais que pertencem a esse grupo
    """
    return mapeamento_reverso.get(grupo, [])


def get_grupos_validos():
    """
    Retorna lista de todos os grupos válidos
    
    Returns:
        list: Lista de nomes de grupos
    """
    return [
        'SEGURANCA_AMBIENTAL',
        'QUALIDADE',
        'INTERNACIONAL',
        'SAUDE',
        'RESPONSABILIDADE_SOCIAL',
        'TRANSPORTE',
        'GESTAO',
        'OUTROS'
    ]