import textwrap
import json

def _print_wrapped(txt: str, width: int = 90, indent: int = 0):
    """
    Imprime o texto integral, respeitando parágrafos (linhas em branco)
    e quebrando as linhas para caber no terminal (como um parágrafo de Word).
    """
    if not isinstance(txt, str):
        print(txt)
        return
    indent_str = " " * indent
    # separa por parágrafos (duas quebras ou linhas em branco)
    paragraphs = [p.strip() for p in txt.replace("\r\n", "\n").split("\n\n")]
    for i, p in enumerate(paragraphs):
        if not p:
            print()  # preserva parágrafo em branco
            continue
        print(textwrap.fill(p, width=width, initial_indent=indent_str, subsequent_indent=indent_str))
        if i < len(paragraphs) - 1:
            print()  # linha em branco entre parágrafos

def pretty_print_modificacao(df, col="modificacao", width: int = 90):
    """
    Imprime a coluna `modificacao` de forma legível, compatível com o módulo
    de processamento (INSTRUÇÕES/PATCH para: nova_norma, alteracao, revogacao,
    retificacao, prorrogacao, republicacao).
    """
    for idx, dado in zip(df.index, df[col]):
        print("="*80)
        print(f"Linha: {idx}")

        if not isinstance(dado, dict):
            print("modificacao (não-dict):")
            _print_wrapped(str(dado), width=width)
            continue

        acao = dado.get("acao", "(sem acao)")
        modo = dado.get("modo")
        print(f"Ação: {acao}" + (f" | Modo: {modo}" if modo else ""))

        # -------- NOVA NORMA --------
        if acao == "nova_norma":
            if modo == "instrucoes":
                for i, it in enumerate(dado.get("instrucoes", []), 1):
                    print(f"- Instrução {i}: {it.get('operacao')}")
                    if it.get("norma_principal"): print("  Norma principal:", it["norma_principal"])
                    if it.get("ementa"):           print("  Ementa:", it["ementa"])
                    if it.get("texto"):
                        print("  Texto:")
                        _print_wrapped(it["texto"], width=width, indent=2)
            else:
                if dado.get("norma_principal"): print("Norma principal:", dado["norma_principal"])
                if dado.get("ementa"):          print("Ementa:", dado["ementa"])
                print("Texto publicável:")
                _print_wrapped(dado.get("texto_publicavel", ""), width=width, indent=2)

        # -------- ALTERAÇÃO --------
        elif acao == "alteracao":
            if modo == "instrucoes":
                tot = dado.get("instrucoes", [])
                parc = dado.get("substituicoes_parciais", [])
                alvo = dado.get("alvo") or {}
                if alvo.get("norma_ref") or alvo.get("dispositivo"):
                    print("Alvo:", alvo.get("norma_ref") or "-", "| Dispositivo:", alvo.get("dispositivo") or "-")
                if tot:
                    print("Alterações (TOTAL):")
                    for i, it in enumerate(tot, 1):
                        print(f"  {i}. Dispositivo: {it.get('dispositivo')}")
                        if it.get("texto_novo"):
                            _print_wrapped(it["texto_novo"], width=width, indent=4)
                if parc:
                    print("Alterações (PARCIAIS):")
                    for i, it in enumerate(parc, 1):
                        print(f"  {i}. '{it.get('expressao_antiga')}' → '{it.get('expressao_nova')}'")
                if not tot and not parc:
                    print("Nenhuma instrução de alteração encontrada.")
            else:
                print("Texto consolidado:")
                _print_wrapped(dado.get("texto_consolidado", ""), width=width, indent=2)

        # -------- REVOGAÇÃO --------
        elif acao == "revogacao":
            if modo == "instrucoes":
                # No módulo, instruções vêm como LISTA; forma/escopo ficam em 'auditoria'
                aud = dado.get("auditoria") or {}
                forma = aud.get("forma", "-")
                escopo = aud.get("escopo", "-")
                print("Forma:", forma)
                print("Escopo:", escopo)

                instrs = dado.get("instrucoes", [])
                if not instrs:
                    print("Sem instruções extraídas.")
                for i, it in enumerate(instrs, 1):
                    op = it.get("operacao")
                    print(f"- Instrução {i}: {op}")
                    if it.get("norma_ref"): print("  Norma:", it["norma_ref"])
                    if op == "revogar_dispositivos":
                        disps = it.get("dispositivos") or []
                        print("  Dispositivos:", ", ".join(disps) if disps else "(nenhum)")
                    if it.get("evidencia"):
                        print("  Evidência:")
                        _print_wrapped(it["evidencia"], width=width, indent=2)
            else:
                if dado.get("escopo") == "total":
                    print("Texto (após revogação total):")
                else:
                    print("Texto (após revogação parcial):")
                _print_wrapped(dado.get("texto_consolidado", ""), width=width, indent=2)

        # -------- RETIFICAÇÃO --------
        elif acao == "retificacao":
            if modo == "instrucoes":
                corrs = dado.get("correcoes", [])
                if not corrs:
                    print("Sem correções extraídas.")
                for i, c in enumerate(corrs, 1):
                    print(f"  {i}. Onde se lê: {c.get('onde_se_le')}")
                    print(f"     Leia-se: {c.get('leia_se')}")
            else:
                print("Texto corrigido:")
                _print_wrapped(dado.get("texto_corrigido", ""), width=width, indent=2)

        # -------- PRORROGAÇÃO --------
        elif acao == "prorrogacao":
            if modo == "instrucoes":
                # No módulo, a lista 'instrucoes' contém 'registrar_prorrogacao'
                for it in dado.get("instrucoes", []):
                    print(f"- Operação: {it.get('operacao')}")
                    print(f"  Nova data ISO: {it.get('nova_data_iso')}")
            else:
                print("Registro de prorrogação:")
                _print_wrapped(dado.get("texto_consolidado") or dado.get("texto_evento") or "", width=width, indent=2)

        # -------- REPUBLICAÇÃO --------
        elif acao == "republicacao":
            escopo = dado.get("escopo", "-")
            print("Escopo:", escopo)
            if modo == "instrucoes":
                for i, it in enumerate(dado.get("instrucoes", []), 1):
                    print(f"- Instrução {i}: {it.get('operacao')}")
                    alvo_ids = it.get("alvo_ids") or (it.get("alvo") or {}).get("ids")
                    if alvo_ids: print("  Alvos:", ", ".join(alvo_ids))
                    t = it.get("texto_para_republicar") or ""
                    if t:
                        print("  Texto:")
                        _print_wrapped(t, width=width, indent=2)
            else:
                if escopo == "integral":
                    print("Texto oficial (republicação integral):")
                else:
                    print("Texto oficial (com republicações parciais aplicadas):")
                _print_wrapped(dado.get("texto_oficial", ""), width=width, indent=2)

        else:
            # fallback: mostra JSON formatado
            print(json.dumps(dado, ensure_ascii=False, indent=2))
