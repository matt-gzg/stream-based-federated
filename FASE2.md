# Fase 2 — Computadores na Praia

**Projeto:** Stream-Based Federated Recommender System
**Fase:** 2 — políticas de sincronização e personalização local do item
**Baseline:** ISGD (reutilizado da fase 1)
**Variantes federadas ativas:** `FISGD`, `FISGD-CONTRIB`, `FISGDP-ESPARSO`
**Variante pausada:** `FISGDP-ADITIVO`
**Tuning:** 10% treino + 10% validação (10-10-80)
**Teste final:** 20% treino + 80% teste (20-80-0)
**Seed:** 42 em todos os testes

---

## 1. Objetivo

Comparar **três formas de sincronizar o modelo federado de itens** sobre o mesmo modelo de fatoração de matrizes em fluxo:

1. **`FISGD`** — FedAvg canônico: todos os clientes que possuem o item recebem o novo vetor global.
2. **`FISGD-CONTRIB`** — FedAvg esparso: só os pares `(uid, item_id)` que enviaram delta na agregação recebem o novo vetor global. É o comportamento do `fisgd_optimized.py` da fase 1.
3. **`FISGDP-ESPARSO`** — personalizado: o cliente preserva a visão local dos itens com que já interagiu; só os itens não interagidos acompanham o global. É o comportamento do `fisgd.py` da fase 1.

O baseline é o **ISGD centralizado**, já ajustado e avaliado na fase 1; **não será rodado de novo**.

Todas as variantes usam **delta/FedAvg** e o **mesmo `iter`**. Não há variante de gradiente nesta fase.

No total, a comparação tem **4 modelos**: ISGD + as 3 variantes federadas.

---

## 2. Modelos

### 2.1 ISGD (baseline, reutilizado)

Para cada evento `(u, i)` no fluxo `iter` vezes:

```
e = 1 − <p_u, q_i>
p_u ← p_u + η (e q_i − λ p_u)
q_i ← q_i + η (e p_u' − λ q_i)
```

O modelo é um único dicionário global de usuários e itens. A avaliação é prequencial: ranqueia, mede e só depois atualiza. Os itens já vistos são mascarados.

**Resultados da fase 1 usados como baseline:**

| Split | HR@20 | NDCG@20 |
|---|---:|---:|
| Validação 10-10-80 | 0,057504 | 0,023105 |
| Teste final 20-80 | 0,052199 | 0,023090 |

### 2.2 `FISGD` — FedAvg canônico (item global + usuário local)

**Ideia:** o vetor de usuário `p_u` é local; os vetores de item `q_i^G` são globais. O cliente usa `q_i^G` para ranquear e mantém apenas uma **cópia transitória** do item para calcular o delta da rodada.

**Fluxo por evento `(u, i)`:**

1. Ranqueia com `q_i^G` e mede HR/NDCG.
2. Atualiza `p_u` e a cópia transitória `q_{u,i}^{tmp}` por SGD:
   ```
   e = 1 − <p_u, q_{u,i}^{tmp}>
   p_u ← p_u + η (e q_{u,i}^{tmp} − λ p_u)
   q_{u,i}^{tmp} ← q_{u,i}^{tmp} + η (e p_u' − λ q_{u,i}^{tmp})
   ```
3. Acumula `Δ_{u,i} = q_{u,i}^{tmp,final} − q_i^{G,início da rodada}` com peso `n_{u,i}`.

**Agregação a cada `T` eventos:**

```
q_i^G ← q_i^G + (Σ_u n_{u,i} Δ_{u,i}) / (Σ_u n_{u,i})
```

**Pós-agregação:** todos os clientes que possuem o item recebem `q_i^G`; a cópia transitória é sincronizada/descartada. O item é global.

### 2.3 `FISGD-CONTRIB` — FedAvg só contribuintes

**Ideia:** mesma de `FISGD`, mas a pós-agregação é parcial. O servidor atualiza `q_i^G` normalmente e sobrescreve a cópia local/base **apenas dos pares `(uid, item_id)` que enviaram delta naquela agregação**.

- Quem contribuiu para o item recebe `q_i^G`.
- Quem possui o item mas não contribuiu naquela rodada **não é atualizado**; a cópia local pode ficar desatualizada.
- O comportamento é o do `fisgd_optimized.py` da fase 1. **Não é FedAvg completo.**

### 2.4 `FISGDP-ESPARSO` — personalizado (PFedRec-inspired)

**Ideia:** o cliente mantém uma **visão local persistente** `q_{u,i}^L` para os itens em `H_u` (itens com que já interagiu). Itens fora de `H_u` usam o global `q_i^G`.

- No ranking: `q_{u,i}^L` para `i ∈ H_u`; `q_i^G` para `i ∉ H_u`.
- O servidor continua agregando os deltas e atualizando `q_i^G`.
- A visão local **não é sobrescrita** na agregação.

**Delta:**

```
Δ_{u,i} = q_{u,i}^L,final − b_{u,i}
```

**Agregação:**

```
q_i^G ← q_i^G + (Σ_u n_{u,i} Δ_{u,i}) / (Σ_u n_{u,i})
```

**Pós-agregação:** para os contribuintes, `b_{u,i} ← q_{u,i}^L` (a visão local é preservada); itens não interagidos continuam sendo lidos de `q_i^G`.

Essa é uma versão **esparsa** da dupla personalização do PFedRec: a visão local existe só para `H_u`, não para o catálogo inteiro.

### 2.5 `FISGDP-ADITIVO` — pausado

Versão inspirada no FedRAP: `q_i^G + r_{u,i}` para itens interagidos, com resíduo local `r_{u,i}`. **Pausada; não entra no grid, no teste nem no ruído desta fase.** Fica como trabalho futuro.

### 2.6 Diferenças entre as variantes

| Situação | `FISGD` | `FISGD-CONTRIB` | `FISGDP-ESPARSO` |
|---|---|---|---|
| Cliente contribuiu para o item | recebe `q_i^G` | recebe `q_i^G` | mantém `q_{u,i}^L` |
| Cliente possui o item, mas não contribuiu | recebe `q_i^G` | **não recebe**; cópia antiga | mantém `q_{u,i}^L` |
| Cliente nunca interagiu | usa `q_i^G` | usa `q_i^G` | usa `q_i^G` |
| Personalização de item | nenhuma | nenhuma para contribuintes; cópia antiga para os demais | alta |
| Custo do broadcast | todos os holders | só contribuintes | não há broadcast (global lido) |
| Risco | sem personalização | cópias não contribuintes desatualizadas | visão local estagnada/divergente |

### 2.7 Delta, peso e snapshot

- **Delta é diferença de modelos**, não gradiente: `Δ = modelo local − base`. É a forma do FedAvg.
- **Peso `n_{u,i}`**: número de interações do par `(u, i)` na rodada. Não usar `n_u` (total do usuário).
- **Snapshot**: `items_global_copy` guarda o estado global do início da rodada. Item novo é adicionado ao `items_global` e o cliente copia o snapshot. Entre agregações, o global não muda; na agregação, o global e o snapshot são atualizados.

### 2.8 Nota sobre a fase 1

O HR abaixo de 1% visto em alguns logs **não foi uma comparação limpa entre “personalizado” e “FedAvg”**. Ele veio de uma combinação de:

- grid inicial com `hidden_dim=70`, `lr=0,1` e `aggregations=20` (intervalo efetivo ~23 mil eventos);
- bug numérico pré-correção (`lr=0,55`, `iter=10`, sem `safe_vector`), que gerava NaN e contaminava o modelo;
- uso do número de rodadas (`aggregations`) em vez do intervalo efetivo na janela de teste.

O HR alto (0,05–0,062) veio do código corrigido/otimizado, com `hidden_dim=200`, `lr=0,12` e intervalo efetivo 20. Os resultados da fase 1 para `FISGD-CONTRIB` servem como **referência histórica**, não como resultado final da fase 2 (o peso muda de `n_u` para `n_{u,i}`).

---

## 3. Dados e splits

| Split | Treino | Validação | Teste | Uso |
|---|---:|---:|---:|---|
| `10-10-80` | 459.657 | 459.657 | 3.677.261 | tuning (treino + validação) |
| `20-80-0` | 919.315 | 3.677.261 | 0 | teste final (20% treino + 80% teste) |

- **Dataset:** MovieLens 32M, apenas `rating == 5`, ordenado por `timestamp`, convertido para implícito `(uid, item_id)`.
- **Tuning:** primeiros 10% como `train_data`, próximos 10% como `validation_data` incremental.
- **Teste final:** primeiros 20% como `train_data`, 80% restante como `validation_data` (usado como teste); `test_data` vazio.
- **Máscara:** itens vistos no treino batch e no fluxo são removidos do ranking.
- **Seed:** 42 em tudo.

---

## 4. Fluxo de otimização de parâmetros

### 4.1 Grid

O tuning é feito na validação 10-10, separadamente para cada variante ativa:

| Variante | Configs |
|---|---:|
| `FISGD` | 61 |
| `FISGD-CONTRIB` | 61 |
| `FISGDP-ESPARSO` | 61 |
| **Total** | **183** |

O grid é estagiário, com o mesmo batch compartilhado entre as variantes:

| Estágio | Dimensões | Combinações | Fixo |
|---|---|---|---:|
| A — coarse | `hidden_dim × reg × lr` | 4 × 3 × 3 = 36 | `iter=8`, `b_iter=1`, `T=20` |
| B — temporal | `iter × T` | 3 × 3 = 9 | melhor de A |
| C — fine | `reg × lr` em torno do melhor | 3 × 3 = 9 | melhor de B |
| D — dimensão | `hidden_dim` em torno do melhor | 5 | melhor de C |
| E — batch | `b_iter` | 2 | melhor de D |

Faixas iniciais:

- `hidden_dim`: {180, 200, 220, 240}
- `reg`: {0.35, 0.40, 0.45}
- `lr`: {0.10, 0.12, 0.14}
- `iter`: {6, 8, 10}
- `b_iter`: {1, 2}
- `aggregation_interval`: {10, 20, 40} (em eventos)
- `k = 20`
- `seed = 42`

### 4.2 Seleção

1. Ordenar por `HR@20` decrescente.
2. Desempate por `NDCG@20` decrescente.
3. Desempate final por tempo.
4. Selecionar o melhor config de cada variante.

**Não há multi-seed**: a decisão é uma seed (42). O top-5 pode ser reportado apenas para transparência.

### 4.3 ISGD

Não entra no grid. Usa os números da fase 1.

### 4.4 Segundo grid (refinamento)

Depois do primeiro grid (183 runs), fazer um **segundo grid local** em torno do melhor config de cada variante. O objetivo é refinar valores que ficaram entre os pontos do primeiro grid.

**Entrada:** top-5 de cada variante e o melhor config `θ*`.

**Como montar as faixas:** manter todos os parâmetros em `θ*` e variar **um por vez** (one-at-a-time):

| Parâmetro | Valores em torno do melhor | Runs |
|---|---|---:|
| `hidden_dim` | `v* + {-20, -10, 0, +10, +20}` | 5 |
| `reg` | `v* + {-0.02, -0.01, 0, +0.01, +0.02}` | 5 |
| `lr` | `v* + {-0.01, -0.005, 0, +0.005, +0.01}` | 5 |
| `iter` | `v* + {-1, 0, +1}` | 3 |
| `b_iter` | `{1, 2}` | 2 |
| `aggregation_interval` | `round(v* × {0.5, 0.75, 1, 1.5, 2})` | 5 |

- **Total OAT:** 25 runs por variante; 75 runs para as 3 variantes.
- **Opcional (pairwise):** se o primeiro grid mostrar interação entre `reg × lr` ou `hidden_dim × aggregation_interval`, rodar um 3×3 em torno do melhor para esses dois pares. Isso adiciona 18 runs por variante (54 no total).
- **Sem mudar:** split 10-10, seed 42, batch compartilhado, `k=20`.

**Critério de aceite:**

1. Ordenar por HR@20; desempate por NDCG@20.
2. Comparar o melhor refinado com o melhor do primeiro grid.
3. Aceitar o refinado se o ganho for **> 0,5% relativo** em HR@20 ou NDCG@20; caso contrário, manter o primeiro (mais simples e menos propenso a overfitting).
4. Se o melhor cair na borda da faixa, estender a faixa uma vez (terceiro grid pequeno) ou parar.
5. Reportar os dois resultados e o top-5; o ganho precisa ser maior que a variabilidade do bootstrap por evento.

**Custo:** 75 runs × ~670 s ≈ 14 h serial; ~2,5 h com 6 workers. Com pairwise: 129 runs ≈ 24 h serial; ~4 h com 6 workers.

**Risco:** com uma seed e muitos configs, o melhor do segundo grid pode ser sorte de validação. Por isso o critério de 0,5% + bootstrap; se o ganho não for claro, ficar com o primeiro.

---

## 5. Fluxo de teste final

Para cada variante, rodar o **vencedor do segundo grid** no **20-80-0**. Se o segundo grid não superar o primeiro pelo critério de 0,5%, usar o melhor do primeiro grid.

- `train_data` = 20% (919.315 eventos);
- `validation_data` = 80% (3.677.261 eventos) como teste incremental;
- `test_data` = vazio.

**Intervalo de agregação proporcional:**

```
aggregations = round(3.677.261 / T*)
```

com `T*` = intervalo efetivo escolhido na validação. O valor original (mesmo número de rodadas) **não** será rodado.

**Uma seed (42).**

**Métricas:**

- HR@20 e NDCG@20;
- médias móveis (janela 5.000; 1.000/20.000 como sensibilidade);
- HR por segmento: usuários frios/quentes, itens head/mid/tail, itens novos/recorrentes;
- **divergência** e **staleness** local-global no `FISGDP-ESPARSO`;
- tempo e custo de sincronização.

**Comparação:** ISGD (reutilizado) × `FISGD` × `FISGD-CONTRIB` × `FISGDP-ESPARSO`.

---

## 6. Ruído (futuro; decisão em aberto)

O bloco de ruído **será feito depois** do baseline e das variantes federadas. A ideia é perturbar o **delta no cliente, antes de enviar para a agregação**, e medir o compromisso entre alterar o que o cliente contribuiu e manter o HR.

**Fixo por enquanto:**

- ruído no **cliente**;
- antes da agregação;
- cobre as **3 variantes ativas**;
- uma seed (42);
- **sem garantia formal de DP**; apenas motivação de privacidade.

**Em aberto (decidir na hora de rodar):**

1. **Mecanismo:** gaussiano (padrão da literatura) × *randomized response* (Minto) × outro.
2. **Clipping:** `C` fixo (p95/p90/valor fixo) × adaptativo por quantil × sem clipping.
3. **Escopo:** clipping por item × client-level (vetor concatenado).
4. **Escala:** como escolher `C` e qual faixa de `σ_rel` varrer.

**Literatura de referência:**

- **DP-SGD / DP-FedAvg:** clipping `C` + ruído gaussiano `σC`.
- **FedRAP:** clipping fixo `τ` + ruído gaussiano no gradiente do item global.
- **Minto et al.:** local DP via *randomized response*, não gaussiano.
- **Adaptive clipping:** `C` em um quantil da distribuição das normas.

A decisão final de mecanismo, clipping e escala fica para o momento em que o ruído for executado.

---

## 7. Estrutura de arquivos

```
stream-based-federated/
├── fase1/          # congelado: isgd.py, fisgd.py, fisgd_optimized.py, grids, DP
├── fase2/          # novo: core, data, experiments, noise, tests
├── params.py
├── load_cache.py
├── load_isgd_cache.py
├── preprocess_ds.py
├── logs/
│   └── fase2/
└── graficos/
    └── fase2/
```

- `fase1/`: código e resultados históricos; não editar.
- `fase2/`: implementação nova com um core parametrizado por `model`:
  - `fisgd` (full);
  - `fisgd_contrib` (só contribuintes);
  - `fisgdp_sparse` (visão local).
- `fisgdp_additive`: pausado, não implementar agora.
- `logs/fase2/` e `graficos/fase2/`: resultados novos.

---

## 8. Decisões travadas

| Decisão | Escolha |
|---|---|
| Baseline | ISGD reutilizado da fase 1 |
| Variantes ativas | `FISGD`, `FISGD-CONTRIB`, `FISGDP-ESPARSO` |
| Variante pausada | `FISGDP-ADITIVO` |
| Forma de atualização | delta/FedAvg apenas |
| `iter` | igual em todas as variantes |
| Peso da agregação | `n_{u,i}` por par `(uid, item_id)` |
| Tuning | 10% treino + 10% validação |
| Grid | 61 configs por variante; 183 no total |
| Segundo grid | refinamento OAT de 25 runs por variante em torno do melhor |
| Teste final | 20% treino + 80% teste; vencedor do segundo grid (ou do primeiro, se o ganho não passar de 0,5%) |
| Intervalo no teste | proporcional (`aggregations = n_teste / T*`) |
| Seed | 42 em tudo |
| Seleção | HR@20 primeiro; NDCG@20 desempate |
| Staleness | incluído como diagnóstico |
| Ruído | futuro; mecanismo/escala em aberto; sem garantia formal |

---

## 9. Referências principais

- Vinagre, Jorge e Gama (2014) — ISGD e avaliação prequencial.
- McMahan et al. (2017) — FedAvg e diferença de modelos.
- McMahan et al. (2018) — DP-FedAvg (referência para o ruído futuro).
- Ammad-ud-din et al. (2019) — filtragem colaborativa federada com item global e usuário local.
- Chai et al. (2021) — FedMF.
- Zhang et al. (2023) — PFedRec e dupla personalização de item.
- Li et al. (2024) — FedRAP e personalização aditiva.
- Minto et al. (2021) — local DP com *randomized response*.
- Abadi et al. (2016) — DP-SGD.
- Andrew et al. (2021) — adaptive clipping.
- Cremonesi et al. (2010); Järvelin e Kekäläinen (2002) — HR e NDCG.
- Harper e Konstan (2015) — MovieLens.
