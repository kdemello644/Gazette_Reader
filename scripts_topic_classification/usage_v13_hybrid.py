"""
usage_v13_hybrid.py - VERSÃO FINAL
Sistema Híbrido V13 para Classificação de Normas do Databricks

CORREÇÕES APLICADAS:
- Usa apenas 'texto_integral' (sem duplicar)
- Captura 'titulo_da_norma' do Databricks
- Adiciona 'texto_completo_norma_similar' da base
- Estrutura final com campos reais do Databricks
"""

import os
from law_classification_v13_hybrid import LawClassificationV13Hybrid
from get_databricks import get_data
import pandas as pd
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


def verificar_arquivos():
    """Verifica se os arquivos necessários existem"""
    arquivos = [
        'law_classification_v13_hybrid.py',
        'modelo_v12_simplificado_final.pkl',
        'base_conhecimento.parquet',
        'get_databricks.py',
        'mapeamento_grupos_v12.py'
    ]
    
    print("\n🔍 Verificando arquivos...")
    faltando = []
    for arquivo in arquivos:
        if os.path.exists(arquivo):
            print(f"✅ {arquivo}")
        else:
            print(f"❌ {arquivo}: NÃO ENCONTRADO")
            faltando.append(arquivo)
    
    if faltando:
        print("\n⚠️  Arquivos faltando:")
        for arq in faltando:
            print(f"   • {arq}")
        return False
    
    return True


def testar_exemplos():
    """Testa o sistema com exemplos pré-definidos"""
    print("\n🧪 TESTANDO SISTEMA V13 HÍBRIDO")
    print("="*60)
    
    try:
        # Inicializar sistema
        sistema = LawClassificationV13Hybrid()
        
        if not sistema.load_v12_model('modelo_v12_simplificado_final.pkl'):
            print("❌ Erro ao carregar modelo V12!")
            return False
        
        if not sistema.load_knowledge_base('base_conhecimento.parquet'):
            print("❌ Erro ao carregar base de conhecimento!")
            return False
        
        print("\n✅ Sistema carregado!")
        
        # Exemplos
        exemplos = [
            {
                'titulo': 'Resíduos Sólidos',
                'texto': "Institui a Política Nacional de Resíduos Sólidos; altera a Lei no 9.605, de 12 de fevereiro de 1998; e dá outras providências."
            },
            {
                'titulo': 'Segurança do Trabalho',
                'texto': "Estabelece normas de segurança do trabalho na construção civil"
            },
            {
                'titulo': 'Qualidade Alimentar',
                'texto': "Regulamenta os padrões de qualidade para alimentos industrializados"
            }
        ]
        
        print(f"\n🔍 Testando {len(exemplos)} exemplos:")
        print("-" * 60)
        
        for i, exemplo in enumerate(exemplos, 1):
            print(f"\n📋 EXEMPLO {i}: {exemplo['titulo']}")
            print(f"Texto: {exemplo['texto'][:100]}...")
            
            # Classificar
            resultado = sistema.classify(exemplo['texto'], '', top_n=3, min_similarity=0.35)
            
            # Exibir resultados
            if resultado.get('classificacoes'):
                print(f"\n   🎯 {len(resultado['classificacoes'])} classificações:")
                for j, classif in enumerate(resultado['classificacoes'][:3], 1):
                    print(f"\n   {j}. Sistema: {classif.get('sistema_gestao', 'N/A')}")
                    print(f"      Grupo: {classif.get('grupo', 'N/A')}")
                    print(f"      Similaridade: {classif.get('similarity_score', 0):.3f}")
                    print(f"      Confiança: {classif.get('confianca', 'N/A')}")
            else:
                print("\n   ⚠️  Nenhuma classificação (similaridade < 0.35)")
        
        print("\n" + "-" * 60)
        print("✅ Teste concluído!")
        return True
        
    except Exception as e:
        print(f"❌ Erro: {e}")
        import traceback
        traceback.print_exc()
        return False


def classificar_databricks():
    """Classifica normas do Databricks usando sistema híbrido V13"""
    print("\n🚀 CLASSIFICAÇÃO HÍBRIDA V13 - DATABRICKS")
    print("="*60)
    
    try:
        # Inicializar sistema
        print("\n📦 Inicializando sistema híbrido...")
        sistema = LawClassificationV13Hybrid()
        
        if not sistema.load_v12_model('modelo_v12_simplificado_final.pkl'):
            print("❌ Erro ao carregar modelo V12!")
            return False
        
        if not sistema.load_knowledge_base('base_conhecimento.parquet'):
            print("❌ Erro ao carregar base de conhecimento!")
            return False
        
        print("✅ Sistema híbrido pronto!")
        
        # Obter dados do Databricks
        print("\n📊 Buscando dados do Databricks...")
        exemplos = get_data()
        
        print(f"✅ {len(exemplos):,} normas carregadas do Databricks")
        
        # Perguntar limite
        limite = input(f"\n🔢 Quantas normas processar? (ENTER = todas {len(exemplos):,}): ").strip()
        if limite:
            try:
                limite = int(limite)
                exemplos = exemplos.head(limite)
                print(f"   Processando {len(exemplos):,} normas")
            except:
                print(f"   ⚠️  Valor inválido, processando todas {len(exemplos):,}")
        
        # Perguntar threshold
        threshold = input("\n🎯 Threshold de similaridade? (ENTER = 0.30): ").strip()
        if threshold:
            try:
                threshold = float(threshold)
            except:
                threshold = 0.30
        else:
            threshold = 0.30
        
        print(f"   Threshold: {threshold}")
        
        print("\n⏳ Iniciando classificação híbrida...\n")
        
        resultados_lista = []
        
        # Importar tqdm
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            print("💡 Instalando tqdm...")
            import subprocess
            subprocess.check_call(['pip', 'install', 'tqdm', '-q'])
            from tqdm import tqdm
            use_tqdm = True
        
        # Barra de progresso
        if use_tqdm:
            pbar = tqdm(total=len(exemplos), desc="Classificando", 
                       bar_format='{desc}: {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
        
        # Classificar cada norma
        for i, row in exemplos.iterrows():
            # ============================================
            # CAMPOS DO DATABRICKS
            # ============================================
            titulo_da_norma = row.get('titulo_da_norma', '')
            origem_publicacao = row.get('origem_publicacao', '')  # NOVO!
            texto_completo = row.get('texto_integral', '')
            
            # ============================================
            # Classificar usando texto_integral
            # ============================================
            resultado = sistema.classify(
                ementa=texto_completo,  # texto_integral completo
                corpo="",  # Vazio! Não duplicar
                top_n=5, 
                min_similarity=threshold
            )
            
            # Processar classificações
            classificacoes = resultado.get('classificacoes', [])
            
            if classificacoes:
                for j, classif in enumerate(classificacoes, 1):
                    resultados_lista.append({
                        # CAMPOS DO DATABRICKS (ORIGEM)
                        'index': i,
                        'titulo_da_norma': titulo_da_norma,
                        'origem_publicacao': origem_publicacao,  # NOVO!
                        'texto_integral': texto_completo[:35000],
                        
                        # CLASSIFICAÇÃO (resultado)
                        'aspecto': j,
                        'sistema_gestao': classif.get('sistema_gestao', ''),
                        'tema': classif.get('tema', ''),
                        'subtema': classif.get('subtema', ''),
                        'obrigacao': classif.get('obrigacao', ''),
                        'grupo': classif.get('grupo', ''),
                        'similarity_score': classif.get('similarity_score', 0),
                        'confianca': classif.get('confianca', ''),
                        
                        # NORMA SIMILAR (BASE DE CONHECIMENTO)
                        'numero_norma_similar': classif.get('nor_cod_similar', ''),
                        'ementa_similar': classif.get('ementa_similar', ''),
                        'texto_completo_norma_similar': classif.get('texto_completo_similar', ''),
                        
                        # METADADOS
                        'multiplas_classificacoes': resultado.get('multiplas_classificacoes', False),
                        'total_aspectos': resultado.get('total_aspectos', 0),
                        'grupo_principal': resultado.get('grupo_principal', ''),
                        'grupo_probabilidade': resultado.get('grupo_probabilidade', 0),
                        'data_classificacao': datetime.now()
                    })
            else:
                # Sem classificação (similaridade abaixo do threshold)
                resultados_lista.append({
                    # CAMPOS DO DATABRICKS (ORIGEM)
                    'index': i,
                    'titulo_da_norma': titulo_da_norma,
                    'origem_publicacao': origem_publicacao,  # NOVO!
                    'texto_integral': texto_completo[:35000],
                    
                    # CLASSIFICAÇÃO (vazia)
                    'aspecto': 1,
                    'sistema_gestao': 'NÃO CLASSIFICADO',
                    'tema': '',
                    'subtema': '',
                    'obrigacao': '',
                    'grupo': resultado.get('grupo_principal', ''),
                    'similarity_score': 0,
                    'confianca': 'NENHUMA',
                    
                    # NORMA SIMILAR (vazia)
                    'numero_norma_similar': '',
                    'ementa_similar': '',
                    'texto_completo_norma_similar': '',
                    
                    # METADADOS
                    'multiplas_classificacoes': False,
                    'total_aspectos': 0,
                    'grupo_principal': resultado.get('grupo_principal', ''),
                    'grupo_probabilidade': resultado.get('grupo_probabilidade', 0),
                    'data_classificacao': datetime.now()
                })
            
            if use_tqdm:
                pbar.update(1)
        
        if use_tqdm:
            pbar.close()
        
        print(f"\n✅ Classificação concluída!")
        
        # Criar DataFrame
        df_resultados = pd.DataFrame(resultados_lista)
        
        # Estatísticas
        print("\n" + "="*60)
        print("📈 RESUMO DA CLASSIFICAÇÃO HÍBRIDA V13:")
        print(f"   • Total de normas processadas: {len(exemplos):,}")
        print(f"   • Total de classificações: {len(resultados_lista):,}")
        
        normas_unicas = df_resultados['index'].nunique()
        print(f"   • Média de classificações/norma: {len(resultados_lista) / len(exemplos):.1f}")
        
        # Distribuição por confiança
        if 'confianca' in df_resultados.columns:
            print(f"\n   Distribuição por confiança:")
            for conf in ['ALTA', 'BOA', 'BAIXA', 'NENHUMA']:
                count = (df_resultados['confianca'] == conf).sum()
                pct = count / len(df_resultados) * 100
                print(f"   • {conf:12s}: {count:6,} ({pct:5.1f}%)")
        
        # Top sistemas
        if 'sistema_gestao' in df_resultados.columns:
            print(f"\n   Top 15 sistemas mais frequentes:")
            top_sistemas = df_resultados['sistema_gestao'].value_counts().head(15)
            for sistema_nome, count in top_sistemas.items():
                pct = count / len(df_resultados) * 100
                sistema_display = sistema_nome[:60] if len(sistema_nome) > 60 else sistema_nome
                print(f"   • {sistema_display:60s}: {count:6,} ({pct:5.1f}%)")
        
        # Distribuição por grupo
        if 'grupo' in df_resultados.columns:
            print(f"\n   Distribuição por grupo:")
            grupo_counts = df_resultados['grupo'].value_counts()
            for grupo, count in grupo_counts.items():
                pct = count / len(df_resultados) * 100
                print(f"   • {grupo:30s}: {count:6,} ({pct:5.1f}%)")
        
        # Salvar resultados
        print("\n💾 Salvando resultados...")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        nome_parquet = f"classificacao_v13_hybrid_FINAL_{timestamp}.parquet"
        nome_excel = f"classificacao_v13_hybrid_FINAL_{timestamp}.xlsx"
        
        # Converter colunas para string (corrigir tipos mistos para Parquet)
        print("   🔧 Convertendo tipos de dados...")
        colunas_para_string = ['numero_norma_similar', 'titulo_da_norma', 'index']
        for col in colunas_para_string:
            if col in df_resultados.columns:
                df_resultados[col] = df_resultados[col].astype(str)
        
        # Converter datetime para string
        if 'data_classificacao' in df_resultados.columns:
            df_resultados['data_classificacao'] = df_resultados['data_classificacao'].astype(str)
        
        # Salvar Parquet
        try:
            df_resultados.to_parquet(nome_parquet, index=False)
            print(f"   ✅ Parquet: {nome_parquet}")
        except Exception as e:
            print(f"   ❌ Erro ao salvar Parquet: {e}")
        
        # Salvar Excel
        try:
            sistema.export_to_excel(df_resultados, nome_excel)
            print(f"   ✅ Excel: {nome_excel}")
        except Exception as e:
            print(f"   ❌ Erro ao salvar Excel: {e}")
        
        print("\n" + "="*60)
        print("✅ PROCESSAMENTO CONCLUÍDO!")
        print("="*60)
        print(f"\n📁 Arquivos gerados:")
        print(f"   • {nome_parquet}")
        print(f"   • {nome_excel}")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Erro: {e}")
        import traceback
        traceback.print_exc()
        return False


def mostrar_informacoes():
    """Mostra informações sobre o sistema"""
    print("\n📊 INFORMAÇÕES DO SISTEMA V13 HÍBRIDO")
    print("="*60)
    
    try:
        sistema = LawClassificationV13Hybrid()
        
        if not sistema.load_v12_model('modelo_v12_simplificado_final.pkl'):
            print("❌ Erro ao carregar modelo V12!")
            return False
        
        if not sistema.load_knowledge_base('base_conhecimento.parquet'):
            print("❌ Erro ao carregar base de conhecimento!")
            return False
        
        # Info V12
        if sistema.v12_classifier:
            grupos = sistema.v12_classifier.classes_
            print(f"\n🎯 Modelo V12 (Classificação de Grupos):")
            print(f"   • Total de grupos: {len(grupos)}")
            print(f"   • Grupos:")
            for grupo in sorted(grupos):
                print(f"      • {grupo}")
        
        # Info Base
        if sistema.knowledge_base is not None:
            print(f"\n📚 Base de Conhecimento (Similarity Search):")
            print(f"   • Total de normas: {len(sistema.knowledge_base):,}")
            
            if 'grupo' in sistema.knowledge_base.columns:
                print(f"\n   Distribuição por grupo:")
                grupo_counts = sistema.knowledge_base['grupo'].value_counts()
                for grupo, count in grupo_counts.items():
                    pct = count / len(sistema.knowledge_base) * 100
                    print(f"   • {grupo:30s}: {count:7,} ({pct:5.1f}%)")
        
        # Info Vectorizers
        if sistema.vectorizers:
            print(f"\n🔤 Vectorizers por Grupo:")
            print(f"   • Total: {len(sistema.vectorizers)} vectorizers")
            for grupo in sorted(sistema.vectorizers.keys()):
                n_normas = len(sistema.vectors[grupo]['indices'])
                n_features = sistema.vectors[grupo]['vectors'].shape[1]
                print(f"   • {grupo:30s}: {n_normas:6,} normas, {n_features:6,} features")
        
        print("\n🎯 Como funciona o V13 Híbrido:")
        print("   1. V12 classifica o GRUPO (8 grupos, 84.2% acurácia)")
        print("   2. Similarity Search busca DENTRO do grupo")
        print("   3. Retorna sistema específico + hierarquia completa")
        print("   4. Acurácia esperada: ~80% (V12 × Similarity)")
        
        return True
        
    except Exception as e:
        print(f"❌ Erro: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Função principal com menu interativo"""
    
    print("\n" + "="*60)
    print("🎯 SISTEMA DE CLASSIFICAÇÃO V13 HÍBRIDO - FINAL")
    print("   V12 (Grupos) + Similarity Search (Sistemas)")
    print("="*60)
    
    if not verificar_arquivos():
        print("\n❌ Arquivos necessários não encontrados!")
        input("\n⏸️  Pressione ENTER para continuar...")
        return
    
    while True:
        print("\n🎮 MENU PRINCIPAL")
        print("="*60)
        print("1. 🧪 Testar com exemplos")
        print("2. 🚀 Classificar do Databricks")
        print("3. 📊 Informações do sistema")
        print("4. ❌ Sair")
        print("="*60)
        
        try:
            opcao = input("\n🎯 Escolha (1-4): ").strip()
            
            if opcao == '1':
                testar_exemplos()
            elif opcao == '2':
                classificar_databricks()
            elif opcao == '3':
                mostrar_informacoes()
            elif opcao == '4':
                print("\n👋 Até logo!")
                break
            else:
                print("❌ Opção inválida. Escolha entre 1-4.")
            
            if opcao in ['1', '2', '3']:
                input("\n⏸️  Pressione ENTER para continuar...")
                
        except KeyboardInterrupt:
            print("\n\n👋 Operação cancelada. Até logo!")
            break
        except Exception as e:
            print(f"\n❌ Erro inesperado: {e}")
            input("⏸️  Pressione ENTER para continuar...")


if __name__ == "__main__":
    main()