import sys
from agent_core import DGPAgent


def main():
    print("=" * 60)
    print("  Agente DGP-SEP v2 — RAG + MCP + Memoria")
    print("=" * 60)

    try:
        agent = DGPAgent()
    except EnvironmentError as e:
        print(f"\n❌ {e}")
        print("Configura GROQ_API_KEY en tu archivo .env y vuelve a intentar.\n")
        sys.exit(1)

    # Modo de pregunta única (CLI)
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        result = agent.chat(query, session_id="cli")
        print(f"\n🤖 {result.text}")
        print(f"   [ruta: {result.route_used} | tokens: {result.tokens_in}in/{result.tokens_out}out]")
        return

    # Modo interactivo
    session_id = "consola"
    print("\n💡 Comandos: 'salir', 'stats', 'nueva sesion'")
    print("─" * 60)

    while True:
        try:
            user_input = input("\n🙋 Tú: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n\n👋 ¡Hasta luego!")
            break

        if not user_input:
            continue

        cmd = user_input.lower()
        if cmd in ("salir", "quit", "exit"):
            print("\n👋 ¡Hasta luego!")
            break
        if cmd == "stats":
            summary = agent.token_log.global_summary()
            print(f"\n📊 Estadísticas globales:")
            for k, v in summary.items():
                print(f"   {k}: {v}")
            continue
        if cmd == "nueva sesion":
            import uuid
            session_id = str(uuid.uuid4())[:8]
            agent.memory.clear(session_id)
            print(f"✓ Nueva sesión: {session_id}")
            continue

        result = agent.chat(user_input, session_id=session_id)
        print(f"\n🤖 DGP: {result.text}")
        print(
            f"   [ruta={result.route_used} | "
            f"tokens={result.tokens_in}in/{result.tokens_out}out | "
            f"{result.latency_ms:.0f}ms]"
        )


if __name__ == "__main__":
    main()
