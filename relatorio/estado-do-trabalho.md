# Estado do trabalho — FISGD / ISGD em streaming federado

**Título do trabalho:** Stream-Based Recommender Systems: Escalabilidade e Privacidade em Aprendizado Federado

**Data:** 2026-11-23
**Repositório:** `stream-based-federated`
**Escopo deste documento:** o que foi feito, o que está em andamento e o plano da fase de privacidade.

---

## 1. Fundamentação Teórica

Esta seção reúne os conceitos necessários para entender o trabalho. O problema estudado envolve três áreas distintas: sistemas de recomendação que aprendem de um fluxo de dados, aprendizado federado e privacidade diferencial. 

A seção 1.1 trata dos sistemas de recomendação em fluxo e de como eles são avaliados. A seção 1.2 apresenta o aprendizado federado e a agregação em cenários de filtragem colaborativa. A seção 1.3 introduz os conceitos fundamentais da privacidade diferencial e os principais mecanismos de proteção. A seção 1.4 apresenta os princípios usados para contabilizar o orçamento de privacidade em processos com várias liberações.

A Tabela 1 resume a notação usada no documento.

**Tabela 1.** Notação.

| Símbolo | Significado |
|---|---|
| `u`, `i` | usuário e item |
| `p_u`, `q_i` | vetores latentes de usuário e de item, em `R^d` |
| `d` | dimensão dos vetores latentes |
| `K` | tamanho da lista recomendada (top-K) |
| `δ_i` | variação do vetor do item `i` produzida por um cliente |
| `C` | limiar de clipping (norma L2 máxima de uma contribuição) |
| `Δ` | sensibilidade L2 do mecanismo |
| `σ` | multiplicador de ruído (desvio = `σ·Δ`) |
| `ε`, `δ` | parâmetros da garantia `(ε, δ)`-DP |
| `α` | ordem da divergência de Rényi |
| `T` | número de liberações em que um usuário aparece |
| `k` | número de clientes que contribuem para um item em uma rodada |
| `n_u` | número de interações do usuário `u` na rodada |
| `B` | divisor público da agregação |

---

### 1.1 Sistemas de Recomendação

#### 1.1.1 Sistemas de Recomendação Baseados em Fluxo de Dados

Grande parte das pesquisas em Sistemas de Recomendação é desenvolvida considerando um cenário de treinamento em lote (batch). As interações são reunidas em um conjunto de dados e utilizadas para ajustar o modelo em etapas periódicas. Quando novas observações são disponibilizadas, elas podem ser incorporadas por meio de um novo ciclo de treinamento, frequentemente utilizando também parte do histórico acumulado [Al-Ghossein et al. 2021]. À medida que o volume de interações aumenta, esse procedimento tende a exigir mais tempo de processamento e memória, além de introduzir uma latência entre a ocorrência de uma interação e sua incorporação ao modelo [Gama and Rodrigues 2007, Al-Ghossein et al. 2021].

Em aplicações mais realistas, nas quais as interações chegam continuamente, os dados podem ser tratados como um fluxo de dados (data stream): uma sequência ordenada de eventos que deve ser processada à medida que os eventos são observados [Gama and Rodrigues 2007, Vinagre et al. 2014]. Nesse cenário, o modelo é atualizado de forma incremental, sem a necessidade de armazenar ou reprocessar todo o histórico de interações. O histórico bruto pode ser descartado após o processamento, enquanto os parâmetros do modelo e outras estatísticas são mantidos. Essa é a abordagem adotada pelos Sistemas de Recomendação Baseados em Fluxo de Dados (Stream-Based Recommender Systems, SBRS), que buscam aprender continuamente com uso controlado de memória [Al-Ghossein et al. 2021, Schmitt and Spinosa 2022].

O processamento em fluxo permite que o modelo incorpore rapidamente as interações mais recentes e acompanhe mudanças no comportamento dos usuários. Além disso, novos usuários e itens podem ser incluídos durante a execução, embora a ausência de histórico suficiente ainda gere o problema de cold start [Schein et al. 2002]. Em contrapartida, o modelo precisa aprender com cada evento no momento em que ele chega e pode não ter a oportunidade de revisitar observações anteriores. Também é necessário lidar com mudanças na distribuição dos dados e nas preferências dos usuários, fenômeno conhecido como concept drift [Gama et al. 2014].

Dessa maneira, o principal desafio dos sistemas de recomendação baseados em fluxo de dados é conciliar atualizações rápidas e uso limitado de memória com a manutenção da qualidade das recomendações ao longo do tempo [Gama and Rodrigues 2007, Al-Ghossein et al. 2021].

#### 1.1.2 Fatoração de Matrizes para Recomendação Incremental

Na filtragem colaborativa, as recomendações são produzidas a partir do histórico de interações entre usuários e itens, sem depender necessariamente de atributos explícitos dos itens [Adomavicius and Tuzhilin 2005]. Uma das abordagens mais utilizadas para esse problema é a fatoração de matrizes. Em vez de representar diretamente todas as interações, o modelo associa a cada usuário e a cada item um vetor latente de dimensão `d`. A afinidade entre um usuário `u` e um item `i` é então estimada pelo produto interno entre esses vetores [Koren et al. 2009]:

```
s(u, i) = <p_u, q_i>                                          (1)
```

em que `p_u` representa o vetor latente do usuário, `q_i` representa o vetor latente do item e `s(u, i)` é a pontuação utilizada para ordenar os itens no ranking. Como a matriz de interações é geralmente esparsa, essa representação reduz o número de parâmetros efetivamente envolvidos em cada atualização.

Em sistemas baseados em feedback positivo, uma interação observada entre `u` e `i` pode ser representada por um erro de predição em relação ao valor-alvo 1:

```
e = 1 − <p_u, q_i>                                            (2)
```

Esse erro mede a distância entre a pontuação atual do par observado e o valor-alvo 1. O ajuste é realizado por descida de gradiente estocástica (SGD): a cada interação, os vetores envolvidos são atualizados na direção que reduz o erro, com taxa de aprendizado `η` e regularização `λ`:

```
p_u ← p_u + η (e · q_i − λ p_u)                                (3)
q_i ← q_i + η (e · p'_u − λ q_i)                               (4)
```

em que `p'_u` é o vetor de usuário depois da atualização da Equação (3).

Na formulação clássica, a fatoração de matrizes costuma ser treinada em lote sobre uma matriz de interações fixa. Por isso, sua aplicação direta não acompanha naturalmente a chegada contínua de novos eventos: a incorporação de novas interações exigiria reprocessar parte do histórico ou executar novos ciclos de treinamento. No entanto, o SGD permite atualizar somente os vetores associados ao usuário e ao item observados, tornando o modelo adequado ao aprendizado incremental. Essa adaptação é conhecida na literatura [Vinagre et al. 2014]. A simplicidade das atualizações também favorece a paralelização e resulta em um custo de memória relativamente baixo em comparação com outras técnicas de recomendação. Uma discussão mais detalhada dos fundamentos teóricos da fatoração de matrizes e do SGD pode ser consultada no trabalho anterior [referência ao TCC].

#### 1.1.3 Avaliação prequencial

Em um fluxo de dados, a avaliação deve respeitar a ordem temporal em que as interações são observadas. Por isso, não é adequado separar os dados aleatoriamente em conjuntos de treino e teste: esse procedimento pode fazer com que o modelo seja treinado com eventos posteriores àqueles usados na avaliação, produzindo uma estimativa otimista e incompatível com o uso em produção. O protocolo utilizado é a avaliação prequencial, também chamada de *test-then-train* [Dawid 1984, Vinagre et al. 2014]. Nele, cada interação é inicialmente tratada como uma observação futura: o modelo faz a recomendação usando apenas o estado disponível antes do evento, a recomendação é avaliada e, somente depois, a interação é incorporada ao modelo.

O procedimento segue a estratégia apresentada por Vinagre et al. (2014):

1. Se o usuário `u_t` já possui uma representação no modelo, utilizar o estado atual para recomendar uma lista com `K` itens. Caso contrário, não é possível gerar uma recomendação personalizada para esse usuário, e o procedimento prossegue diretamente para a atualização;
2. avaliar a lista de recomendações em relação ao item observado `i_t`;
3. atualizar o modelo com a interação `(u_t, i_t)`;
4. prosseguir para a próxima observação do fluxo.

No caso de usuários conhecidos, o item observado não é utilizado para construir o ranking antes da avaliação. Isso evita que a resposta correta seja inserida artificialmente na lista recomendada e garante que as métricas meçam a capacidade de predição do modelo.

Se `M_{t−1}` é o modelo antes do evento `t` e `M_t` o modelo depois, o procedimento é

```
avaliar(M_{t−1}, (u_t, i_t)) ;  M_t = atualizar(M_{t−1}, (u_t, i_t))    (5)
```

Assim, a avaliação acompanha a ordem causal e aproxima o desempenho que o sistema teria em produção. O protocolo também permite que o modelo se adapte ao fluxo: cada evento pode influenciar as recomendações dos eventos posteriores, mas nunca as recomendações feitas antes de sua ocorrência.

#### 1.1.4 Métricas de ranking e nível de acaso

Cada interação observada fornece um único item relevante: o item `i_t` que de fato apareceu no evento. As métricas de ranking verificam se esse item foi recomendado e, quando ele aparece, em que posição foi colocado. Seja `r_t` a posição do item observado no ranking do evento `t`, usando posições iniciadas em 1, e seja `N` o número de eventos com avaliação válida. O Hit Rate@K (HR@K) é a proporção de eventos em que o item observado aparece entre os `K` primeiros [Al-Ghossein et al. 2021]:

```
HR@K = (1/N) Σ_t 1[ r_t ≤ K ]                                 (6)
```

O NDCG@K atribui mais peso aos acertos nas primeiras posições da lista [Järvelin and Kekäläinen 2002, Nikolakopoulos and Karypis 2020]:

```
NDCG@K = (1/N) Σ_t 1[ r_t ≤ K ] / log2(r_t + 1)               (7)
```

Quando o item observado não aparece no ranking, sua contribuição para ambas as métricas é zero; quando aparece, sua contribuição para o NDCG depende de sua posição. Antes da avaliação, os itens que o usuário já viu são removidos do conjunto de candidatos. Sem essa filtragem, o modelo poderia ser recompensado por recomendar novamente um item já consumido, e a métrica deixaria de medir a descoberta de novas interações.

Para saber se um HR é bom, é preciso compará-lo com o acaso. Com `|C_t|` candidatos no instante `t`, um ranking aleatório acerta com probabilidade `K/|C_t|`. Como o catálogo cresce ao longo do fluxo, a referência é a média dessa probabilidade [Cremonesi et al. 2010]:

```
E[HR@K] = (1/N) Σ_t min(1, K / |C_t|)                         (8)
```

Usar o tamanho final do catálogo nessa conta subestima o acaso e faz o modelo parecer melhor do que é. O baseline também precisa ser calculado do mesmo jeito que o modelo: mesmos candidatos, mesmos itens já vistos removidos.

Uma segunda referência é recomendar os `K` itens mais populares até o momento, usando apenas as interações anteriores à avaliação. Em bases de cauda longa esse baseline é forte [Cremonesi et al. 2010, Steck 2011], e a comparação mostra se o modelo aprendeu algo além da frequência.

---

### 1.2 Aprendizado federado

#### 1.2.1 O paradigma federado

Em aprendizado federado, o conjunto de dados permanece distribuído entre os participantes do processo. Em vez de reunir as observações em um servidor central, cada cliente utiliza seus dados locais para atualizar uma cópia do modelo e envia ao servidor apenas os resultados dessa atualização [McMahan et al. 2017, Yang et al. 2019]. Dessa forma, o treinamento permite aproveitar o conhecimento produzido por múltiplas fontes sem centralizar diretamente as informações individuais.

Uma das estratégias fundamentais nesse paradigma é o FedAvg. Em uma rodada `t`, o servidor seleciona um conjunto de clientes e distribui o modelo global `w_t`. Cada cliente selecionado realiza uma ou mais etapas de treinamento local e obtém uma versão `w_t^k`; em seguida, o servidor agrega essas versões, normalmente por uma média ponderada pelo número de exemplos locais `n_k`:

```
w_{t+1} = Σ_k (n_k / n) · w_{t+1}^k ,   n = Σ_k n_k              (9)
```

O modelo agregado é distribuído novamente aos participantes na rodada seguinte. Esse processo combina aprendizado local e consolidação global sem exigir que as interações sejam transferidas ao servidor.

A vantagem principal do aprendizado federado é reduzir a exposição dos dados locais, mas essa arquitetura não elimina todos os riscos de privacidade: atualizações de parâmetros podem conter informações inferíveis sobre os exemplos usados no treinamento e, portanto, ainda podem exigir mecanismos adicionais de proteção [Kairouz et al. 2021]. Além disso, o desempenho depende de fatores como frequência de participação, heterogeneidade dos clientes, disponibilidade de dados e capacidade de comunicação.

No contexto de sistemas de recomendação, os conjuntos locais são frequentemente pequenos, esparsos e não independentes nem identicamente distribuídos (non-IID). Cada usuário ou dispositivo observa apenas uma parcela do catálogo e apresenta preferências que podem diferir significativamente das demais [Yang et al. 2019, Silva et al. 2023]. Nessas condições, modelos locais podem representar melhor usuários individuais, ao passo que modelos totalmente globais tendem a capturar padrões comuns a todo o grupo. O principal desafio é conciliar esses dois níveis de representação sem compartilhar diretamente os dados privados.

#### 1.2.2 Agregação em filtragem colaborativa federada

Em uma arquitetura federada, os vetores de usuário podem permanecer nos respectivos dispositivos, enquanto os vetores de itens são compartilhados e agregados pelo servidor [Ammad-ud-din et al. 2019, Chai et al. 2021]. Essa separação reduz a transferência de informações diretamente identificáveis e permite que a preferência individual seja representada por parâmetros que não saem do cliente.

Cada cliente recebe uma cópia dos vetores de itens necessários à sua atividade local, usa essas informações para gerar recomendações e atualiza os vetores de usuário e de itens a partir das interações observadas. A contribuição enviada ao servidor pode corresponder apenas aos vetores ou às diferenças de vetores modificados por aquele cliente, em vez de todo o catálogo. O servidor agrega as contribuições disponíveis e publica uma representação global atualizada dos itens [Yi et al. 2021, Zhang et al. 2023].

A agregação pode ser feita por média simples, média ponderada ou por outra regra definida pelo protocolo. Em todos os casos, cada vetor compartilhado representa o consenso das contribuições associadas ao respectivo item. Quando apenas uma parte dos itens é modificada em uma atualização, a agregação é esparsa: os parâmetros não envolvidos permanecem inalterados. Essa estrutura é especialmente relevante em catálogos grandes, nos quais transmitir e processar o modelo completo em cada comunicação seria computacionalmente caro [Sayapin et al. 2024].

As atualizações agregadas também apresentam heterogeneidade. Itens populares podem receber contribuições de muitos usuários em um mesmo intervalo, enquanto itens pouco observados podem receber apenas uma contribuição ou nenhuma. Essa diferença influencia tanto a estimativa dos vetores quanto a sensibilidade das agregações, pois a quantidade de informações combinadas varia conforme o item.

#### 1.2.3 Personalização

Uma recomendação federada precisa equilibrar o conhecimento compartilhado entre usuários com as preferências específicas de cada participante. Uma estratégia consiste em manter o vetor de usuário local e compartilhar apenas parâmetros globais associados aos itens [Ammad-ud-din et al. 2019]. Nesse formato, o vetor local representa as preferências pessoais, enquanto os vetores compartilhados codificam padrões comuns derivados das contribuições dos clientes.

Outra estratégia consiste em manter no cliente uma cópia dos vetores locais dos itens e compará-la com a última versão recebida do servidor [McMahan et al. 2017, Yi et al. 2021, Li et al. 2024]. A contribuição de uma interação pode ser representada pela diferença entre esses estados:

```
δ_u,i = q_local(u, i) − q_base(u, i)                            (10)
```

Após a agregação, a base local é atualizada para refletir o estado global vigente. A cópia local permite que o modelo preserve adaptações recentes às preferências do cliente, enquanto a versão agregada incorpora o conhecimento coletivo.

As contribuições locais também podem ser combinadas por uma média ponderada [McMahan et al. 2017]. Por exemplo, dado o vetor de atualização `δ_u,i` associado ao usuário `u` e ao item `i`, uma regra ponderada pela quantidade de exemplos locais `n_u` pode ser escrita como

```
update(i) = Σ_u n_u · δ_u,i  /  Σ_u n_u                          (11)
```

Essa ponderação atribui maior influência aos participantes ou aos usuários que forneceram mais exemplos. Alternativamente, uma média simples trata todas as contribuições de forma igual. O critério escolhido afeta a convergência, a sensibilidade à heterogeneidade dos dados e a privacidade das informações agregadas.

Em qualquer dessas estratégias, a personalização envolve um compromisso [Kairouz et al. 2021]. Um modelo estritamente local dispensa a comunicação e reduz a exposição dos dados, mas abre mão dos padrões coletivos que costumam melhorar a qualidade das recomendações [Sayapin et al. 2024]. Atualizações locais podem adaptar rapidamente o modelo às preferências individuais, mas um estado excessivamente local pode perder padrões comuns e aumentar a instabilidade em usuários ou itens pouco observados. Por outro lado, um modelo excessivamente global pode suprimir características específicas dos participantes. A combinação adequada deve preservar tanto a utilidade da informação compartilhada quanto a representação de preferências particulares [Silva et al. 2023].

Manter parâmetros de personalização no cliente também afeta a escalabilidade da arquitetura federada [Li et al. 2024]. A comunicação pode ser reduzida ao transmitir apenas atualizações associadas aos itens modificados, em vez do modelo completo. Como contrapartida, o cliente precisa armazenar parâmetros locais e manter cópias sincronizáveis com a versão global. A existência de diferentes estados locais também pode ampliar a divergência do modelo, principalmente quando os itens apresentam volumes de interação muito distintos.

---

### 1.3 Privacidade diferencial

#### 1.3.1 Definição formal

Privacidade diferencial é uma propriedade de mecanismos aleatórios aplicados a conjuntos de dados. Um mecanismo `M` satisfaz `(ε, δ)`-privacidade diferencial se, para quaisquer dois conjuntos vizinhos `D` e `D'` e qualquer evento `S` no contradomínio de `M`,

```
Pr[M(D) ∈ S] ≤ e^ε · Pr[M(D') ∈ S] + δ                           (12)
```

O parâmetro `ε` limita a possibilidade de distinguir os resultados produzidos a partir de conjuntos vizinhos: quanto menor seu valor, maior é a semelhança exigida entre as distribuições. O parâmetro `δ` indica a probabilidade de o limite associado a `ε` não ser cumprido. Quando `δ = 0`, a garantia é chamada de privacidade diferencial pura; quando `δ > 0`, trata-se de privacidade diferencial aproximada [Dwork and Roth 2014].

A definição de conjuntos vizinhos determina a unidade protegida pelo mecanismo. No nível de registro, `D` e `D'` diferem por uma única interação. No nível de usuário, diferem pelo conjunto completo de interações associado a uma pessoa. No nível de item, diferem pelas interações relacionadas a um único item. Em sistemas de recomendação, o dado sensível é o histórico de interações do usuário; por isso, a proteção no nível de usuário é mais adequada do ponto de vista conceitual, embora seja mais restritiva do que a proteção no nível de registro [Friedman et al. 2015].

#### 1.3.2 Sensibilidade e mecanismo gaussiano

A sensibilidade L2 de uma função `f` mede a maior variação que uma unidade protegida pode produzir em sua saída:

```
Δ₂f = max_{D ~ D'} ‖f(D) − f(D')‖₂                               (13)
```

Uma das formas mais comuns de tornar uma consulta privada é utilizar o mecanismo gaussiano. Em vez de publicar diretamente `f(D)`, o mecanismo publica `f(D) + z`, em que `z ~ N(0, σ²Δ₂f²I)`. Esse mecanismo garante `(ε, δ)`-DP quando os parâmetros são escolhidos adequadamente [Dwork and Roth 2014].

Uma condição suficiente e conservadora é

```
σ ≥ sqrt(2 ln(1.25/δ)) / ε                                       (14)
```

para `ε ≤ 1`. Em aplicações práticas, a contabilidade pode usar limites mais precisos, especialmente quando o mecanismo é aplicado várias vezes.

Em modelos com vetores de dimensão `d`, o ruído é aplicado a cada componente. Embora o desvio padrão por componente seja determinado pelos parâmetros do mecanismo, a norma esperada do vetor perturbado cresce com `√d`. Assim, a privacidade de modelos vetoriais depende simultaneamente da sensibilidade da consulta, da dimensão dos parâmetros e do número de liberações.

#### 1.3.3 Clipping

Em muitos processos de agregação, a magnitude das contribuições individuais não é conhecida. Para garantir uma sensibilidade finita, uma prática comum é limitar a norma de cada contribuição por meio do *clipping*:

```
clip(x, C) = x · min(1, C / ‖x‖)                                 (15)
```

Quando todas as contribuições têm norma limitada por `C`, a soma agregada tem sensibilidade limitada por `C`. Esse limite permite calibrar o ruído independentemente das magnitudes reais das atualizações.

A escolha de `C` representa um compromisso entre precisão e privacidade. Um limite muito pequeno reduz contribuições informativas e pode introduzir viés no modelo. Um limite muito grande conserva mais informação, mas exige maior ruído para manter o mesmo orçamento de privacidade. Na prática, `C` pode ser definido a partir do domínio, de quantis das normas observadas ou de uma análise que não exponha informações sensíveis [Zhang et al. 2022].

#### 1.3.4 Composição e contabilidade por RDP

Uma consulta privada pode ser publicada uma única vez ou repetida ao longo do processo de aprendizado. Nesse último caso, o orçamento de privacidade é consumido pela composição dos mecanismos. Embora a composição sequencial permita somar os orçamentos individuais, esse limite costuma ser conservador quando o número de liberações é grande.

A privacidade diferencial de Rényi (RDP) fornece uma contabilidade mais precisa. Para uma ordem `α > 1`, o orçamento composto é

```
ε_RDP(α) = Σ_i ε_i(α)                                            (16)
```

Para o mecanismo gaussiano com razão ruído/sensibilidade `σ`, cada liberação contribui com

```
ε_i(α) = α / (2σ²)                                               (17)
```

As garantias obtidas em RDP podem ser convertidas para `(ε, δ)`-DP por

```
ε = min_α [ ε_RDP(α) + ln(1/δ) / (α − 1) ]                       (18)
```

[Mironov 2017, Mironov et al. 2019].

Essa contabilidade é especialmente relevante em aprendizado federado e incremental, pois atualizações podem ser publicadas diversas vezes ao longo do treinamento. O orçamento total não depende apenas do ruído aplicado em uma rodada: depende também da frequência com que um usuário participa das liberações.

#### 1.3.5 Privacidade local e central

O mecanismo de ruído pode ser aplicado em diferentes pontos da arquitetura. Na privacidade local, cada participante perturba sua própria contribuição antes de enviá-la ao servidor. Nesse modelo, o agregador não precisa ser considerado confiável em relação às mensagens individuais.

Na privacidade central, o agregador recebe as contribuições sem ruído local e aplica uma perturbação ao resultado consolidado. Esse modelo exige confiança no agregador, mas permite que o ruído seja aplicado uma única vez à soma ou à média, em vez de ser acumulado em todas as mensagens.

| | Ruído aplicado | Confiança exigida | Diluição pela agregação |
|---|---|---|---|
| Local | por contribuição, no cliente | nenhuma em relação ao agregador | não há |
| Central | no resultado agregado | agregador confiável | pode haver diluição pela soma |

Quando `k` contribuições independentes são perturbadas localmente, o ruído agregado tende a aumentar com `√k`. A perturbação central pode ser calibrada diretamente para a sensibilidade da agregação e não acumula o ruído de cada participante separadamente. A diferença entre os modelos não envolve apenas a quantidade de ruído: também determina quais informações são visíveis ao servidor e em qual agente é depositada a confiança.

#### 1.3.6 Pós-processamento e o divisor público

A privacidade diferencial é preservada sob pós-processamento. Se `M` garante `(ε, δ)`-DP e `g` é uma transformação que não utiliza os dados originais, então `g(M(D))` também garante a mesma privacidade [Dwork and Roth 2014]. Essa propriedade permite aplicar operações como ordenação, arredondamento ou escala sem consumir novo orçamento.

Publicar a soma das contribuições limitadas,

```
S(D) = Σ_i clip(δ_i, C)                                          (19)
```

é uma consulta com sensibilidade limitada por `C`. Dividir essa soma por uma constante pública `B` também é uma operação de pós-processamento, pois `B` é conhecido antes da consulta e não depende dos dados. Nesse caso, a sensibilidade passa a ser `C/B`.

Em contrapartida, dividir pelo número de contribuintes ou pela soma de pesos obtida a partir do conjunto de dados transforma o divisor em uma estatística adicional do próprio conjunto. Essa operação não pode ser considerada pós-processamento, porque a função aplicada passa a depender dos dados protegidos. A calibração do ruído baseada em `C/B` deixa de ser válida, ainda que o numerador tenha sido perturbado.

Essa restrição exige que o divisor seja definido independentemente dos dados ou que o próprio divisor seja tratado como uma consulta privada. A primeira opção permite uma garantia formal simples, mas pode mudar a escala da média quando o número real de contribuições difere do esperado. A segunda opção exige contabilizar o custo de privacidade da divulgação ou utilização desse divisor.

Em aprendizado federado, esse problema também ocorre em agregações ponderadas. Quando os pesos dependem da quantidade de exemplos ou da frequência de participação de cada usuário, o fator de normalização pode carregar informação específica do conjunto de dados. Para garantir privacidade diferencial, o protocolo precisa fixar esses pesos por uma regra pública ou aplicar ruído e contabilidade às estatísticas utilizadas na normalização.

#### 1.3.7 Alcance da garantia

Em uma garantia no nível de usuário, a privacidade diferencial limita o que pode ser inferido sobre a participação do conjunto de interações dessa pessoa no processo publicado. Ela não significa, necessariamente, que todos os metadados associados à interação estejam protegidos.

Se o agregador recebe diretamente a identidade do participante e o identificador do item atualizado, esse padrão de participação pode ser observado mesmo que os vetores tenham sido perturbados. Da mesma forma, o mecanismo pode não proteger informações divulgadas por fontes externas ao processo formal de privacidade.

Técnicas como agregação segura podem impedir que o servidor observe contribuições individuais e permitir que ele receba apenas o resultado agregado [Bonawitz et al. 2017, Chen et al. 2022]. Nesse sentido, agregação segura e privacidade diferencial são complementares: a primeira protege o conteúdo durante a coleta, enquanto a segunda limita o que pode ser inferido a partir do resultado publicado.

Por isso, uma afirmação de privacidade deve especificar a unidade protegida, o modelo de confiança, as informações visíveis ao agregador e as liberações consideradas pela composição. Nenhum mecanismo isolado protege simultaneamente todos esses aspectos sem considerar o protocolo completo em que é aplicado.

---

### 1.4 Contabilidade do orçamento de privacidade

A contabilidade de privacidade soma os efeitos das liberações realizadas ao longo de um processo. Em sistemas que compartilham atualizações por grupos ou períodos, uma mesma unidade protegida pode participar de várias liberações. Seja `T` o número de liberações nas quais essa unidade aparece. Com `δ` fixo e `T` liberações gaussianas de razão ruído/sensibilidade `σ`, a expressão (18) assume a forma

```
ε = min_α [ T·α/(2σ²) + ln(1/δ)/(α−1) ]                          (20)
```

Essa relação mostra que o orçamento final depende do número de liberações e da razão entre ruído e sensibilidade. Mesmo que o mecanismo aplicado em cada etapa seja idêntico, a composição pode produzir um `ε` crescente à medida que `T` aumenta. Por isso, a contabilidade deve considerar não apenas o parâmetro do mecanismo, mas também a frequência e o padrão de participação da unidade protegida.

Se unidades diferentes participam de quantidades distintas de liberações, o orçamento pode variar entre elas. Nesse caso, uma análise agregada pode ocultar participantes com maior exposição. Uma descrição adequada da garantia deve indicar a unidade utilizada na contabilidade, o número máximo ou a distribuição de liberações consideradas e a ordem `α` utilizada na conversão de RDP para `(ε, δ)`-DP.

---

## 2. Trabalhos Relacionados

Esta seção discute três trabalhos que servem de referência direta para as áreas apresentadas na seção 1: recomendação incremental em fluxo, aprendizado federado em dispositivos e privacidade em recomendação federada. Para cada um, descreve-se o problema tratado, a proposta dos autores e a diferença em relação a este trabalho.

### 2.1 Recomendação incremental em fluxo

Vinagre, Jorge e Gama (2014) tratam da recomendação com feedback positivo em fluxo de dados. O problema é que os modelos de fatoração de matrizes tradicionais assumem um conjunto fixo de dados e precisam ser retreinados quando novas interações chegam, o que se torna inviável em fluxos contínuos [Vinagre et al. 2014].

Os autores propõem o ISGD (*Incremental Stochastic Gradient Descent*), que atualiza os vetores de usuário e de item com um único passo de gradiente por interação observada. O modelo não armazena o histórico nem retreina sobre ele: cada evento é usado uma vez e descartado. A avaliação é feita de forma prequencial, com o modelo medido antes de incorporar cada evento.

Este trabalho usa a mesma regra de atualização como ponto de partida e o ISGD como baseline centralizado. A diferença está no escopo: aqui o treinamento é distribuído entre clientes, as atualizações de item são agregadas por um servidor e o objeto de estudo é o efeito de mecanismos de privacidade sobre esse processo. O ISGD não trata de federação nem de privacidade.

### 2.2 Aprendizado federado em dispositivos

Sayapin et al. (2024) estudam a predição do próximo aplicativo em dispositivos móveis. O problema combina dados sequenciais, distribuídos entre dispositivos e sensíveis; o servidor é tratado como não confiável.

Os autores propõem o SeqMF (*Sequential Matrix Factorization*) e um esquema de treinamento federado. Os vetores associados aos usuários podem ser atualizados localmente, enquanto os vetores associados aos itens são compartilhados por meio do processo colaborativo. Para proteger o que é transmitido, propõem o QHarmony, um mecanismo de privacidade diferencial local [Sayapin et al. 2024].

Este trabalho compartilha a separação entre parâmetros locais e globais, mas difere em três pontos. O alvo é a recomendação top-K de itens, e não a predição sequencial do próximo aplicativo. O protocolo é orientado a um fluxo contínuo, com agregação por item e cópias locais persistentes, em vez de ciclos com uma matriz global. E a privacidade é tratada de forma comparativa: são avaliadas as variantes local e central com contabilidade RDP, em vez de um único mecanismo local.

### 2.3 Privacidade em recomendação federada

Minto et al. (2021) tratam da privacidade das atualizações em filtragem colaborativa federada com feedback implícito. O ponto de partida é que as atualizações transmitidas pelos clientes podem revelar informações sobre as interações que as originaram.

Os autores propõem uma filtragem colaborativa federada com privacidade diferencial local no nível de usuário. Além de perturbar os gradientes enviados pelos clientes, introduzem uma rede proxy que remove metadados e embaralha os relatórios antes de encaminhá-los ao servidor. Dessa forma, a recomendação busca reduzir tanto a informação revelada pelas atualizações quanto a possibilidade de vincular mensagens consecutivas ao mesmo usuário. O compromisso entre proteção e qualidade das recomendações é avaliado em conjuntos de dados de interação implícita [Minto et al. 2021].

Diferentemente, este trabalho não propõe um novo mecanismo. Parte do mecanismo gaussiano com contabilidade RDP e investiga um aspecto anterior ao ruído: a própria normalização da agregação. Como discutido na seção 1.3.6, um divisor dependente dos dados invalida a calibração do ruído, e o custo de substituí-lo por um divisor público é medido neste trabalho.


---

## 3. Materiais e Métodos

Esta seção descreve os dados, o modelo, o protocolo de avaliação, a implementação e o delineamento dos experimentos. Os resultados de cada etapa são apresentados nas seções 6 a 10.

### 3.1 Dados

Foi utilizado o conjunto MovieLens 32M (inserir referência Harper e Konstan), que contém avaliações explícitas de filmes, nos valores de 0,5 a 5. No pré-processamento, apenas as avaliações com nota 5 foram mantidas. Cada avaliação restante foi convertida em uma interação implícita, ou seja, binarizada (referência ao vinagre). As interações foram ordenadas por `timestamp` antes da divisão, o que preserva a ordem cronológica em que as preferências se manifestam. Após o filtro, restaram 4.596.577 interações, cerca de 14% das 32 milhões de avaliações originais.

Foram usados dois particionamentos. No primeiro, 10% das interações formam o treino inicial, 10% a validação e 80% a janela de teste. A validação é usada para ajustar hiperparâmetros e comparar modelos; o teste nunca é usado no ajuste. No segundo particionamento, 20% formam o treino inicial e 80% a janela incremental. 

### 3.2 Modelo e variantes

O modelo é a fatoração de matrizes com feedback implícito descrita na seção 1.1.2. Os vetores latentes têm dimensão `d = 200`, e o ajuste usa SGD com taxa de aprendizado 0,12, regularização 0,40 e 8 iterações por interação. Os vetores são inicializados com `N(0, 0,1)` e passam por uma época de treinamento em lote sobre o conjunto de treino antes da fase incremental. Esses valores são o ótimo obtido na busca descrita na seção 7 e permanecem fixos em todas as execuções posteriores.

Foram implementadas duas variantes de treinamento.

**ISGD.** Mantém um único modelo global. Para cada interação `(u, i)`, calcula o erro `e = 1 − <p_u, q_i>` e atualiza `p_u` e `q_i` pelas equações (3) e (4) da seção 1.1.2. O vetor de usuário é atualizado e reutilizado no evento seguinte, e o vetor de item é atualizado no lugar. Não há agregação: todas as interações passam pelo mesmo modelo. Essa variante é o baseline centralizado.

**FISGD.** Distribui o treinamento entre clientes. Cada usuário mantém o próprio vetor `p_u` e uma cópia local dos vetores dos itens com que interagiu. A cada interação, o cliente atualiza `p_u` e a cópia local. A cada 20 eventos, o servidor coleta os deltas — a diferença entre a cópia local e a referência da última agregação —, agrega as contribuições por item e atualiza a matriz global. Em seguida, cada cliente atualiza a referência para o valor local corrente, de modo que o próximo delta meça apenas o trabalho novo. O vetor de usuário nunca é transmitido.

### 3.3 Protocolo de avaliação

A avaliação é prequencial: para cada interação, o modelo gera o ranking e é medido antes de ser atualizado com o próprio evento. Antes do ranking, os itens já vistos pelo usuário são removidos. As métricas são HR@20 e NDCG@20, descritas na seção 1.1.4, e cada execução reporta também o tempo total.

A dificuldade do ranking depende do tamanho do catálogo no instante da avaliação. Por isso, o acaso é calculado evento a evento, pela média de `K/|C_t|`, e não pelo tamanho final do catálogo. Um ranker de popularidade é usado como segunda referência.

A agregação do FISGD ocorre a cada 20 eventos. O número de rodadas não é fixo: resulta da divisão do tamanho da janela pelo intervalo. Na validação, são 22.983 rodadas; na janela de 80%, 183.864. Essa diferença importa porque o número de liberações por usuário depende do intervalo de agregação, e qualquer comparação entre janelas precisa considerar essa composição.

### 3.4 Implementação

O código foi escrito em Python com NumPy, sem bibliotecas de aprendizado federado. O servidor mantém a matriz global de itens; cada cliente mantém o vetor de usuário, a cópia local dos itens que tocou e uma referência para o cálculo dos deltas. A avaliação usa uma cópia densa da matriz de itens para o cálculo dos escores.

As execuções são determinísticas: a semente do modelo é 42 e os vetores iniciais são gerados por `numpy.random` com essa semente. Os experimentos rodaram em uma máquina com 12 núcleos lógicos e 32 GB de memória, com as threads de BLAS limitadas a uma por processo. Os registros ficam em arquivos de log append com o PID do processo, e os resultados de cada configuração são gravados em CSV.

### 3.5 Delineamento experimental

O trabalho foi conduzido em quatro etapas. A primeira corrigiu os problemas numéricos do código e verificou a equivalência dos resultados por meio de um teste A/B. A segunda executou uma busca em grade com 121 configurações na validação. A terceira avaliou as melhores configurações na janela de teste e no particionamento 20-80, para verificar a generalização. A quarta investigou o efeito da privacidade, com dois modos de agregação e varredura do multiplicador de ruído.

Na fase de privacidade, cada configuração é executada com clipping calibrado no percentil 95 das contribuições do respectivo modo e com ruído gaussiano de desvio `σC`. O orçamento é calculado por RDP com `δ = 10⁻⁵`, conforme a seção 1.4. Cada execução registra HR@20, NDCG@20, tempo e o `ε` correspondente, permitindo comparar as configurações no eixo utilidade × privacidade.

### 3.6 Reprodutibilidade

Todos os experimentos usam a mesma semente de modelo. O ruído tem semente própria, o que permite repetir a mesma sequência de perturbações entre valores de `σ` e comparar as curvas de forma pareada. Os scripts de execução, os caches de dados e os artefatos de resultado são descritos na seção 13.

---

## 4. Resumo executivo

O trabalho passou por três etapas concluídas e está entrando numa quarta:

| Etapa | Status | Resultado principal |
|---|---|---|
| 1. Correção e otimização do código | concluída | FISGD saiu de HR@20 ≈ 0,005 (quebrado) para ≈ 0,049 |
| 2. Busca de hiperparâmetros (10-10-80) | concluída | 121 configs, ótimos interiores; melhor HR@20 = 0,0626 na validação |
| 3. Avaliação out-of-sample (80% de teste) | concluída | **ISGD supera FISGD em ~6%** na janela grande |
| 4. Fase de privacidade | **em andamento** | duas fronteiras (relaxada e estrita) medidas na validação; confirmação no teste pendente |

**Achado mais forte do trabalho:** a vantagem do FISGD **inverte** quando o catálogo cresce. Ele ganha na validação (catálogo 3,2k) e perde na janela de 80% (catálogo 35k).

**Achado mais forte da fase de privacidade:** **na validação, o custo de tornar a garantia formal válida é de −52,5% antes de qualquer ruído; na janela 20-80, esse custo não se repete.** A agregação do FISGD normaliza por um denominador que depende dos dados (`Σ n_u`, média 7,9), e a privacidade diferencial exige denominador público. Na validação, trocar um pelo outro reduz o HR@20 de 0,0625 para 0,0297 sem adicionar uma única perturbação; na janela de 3,68M, os dois baselines empatam (0,0494 contra 0,0488), porque o modelo é dominado pelo treino batch. Em ambos os regimes, o ruído necessário para `ε ≤ 10³` leva as variantes ao nível do acaso (≈ 0,009 na validação, ≈ 0,002 no 20-80). Em outras palavras: **nesta arquitetura, a privacidade diferencial formal não admite um ponto de operação útil** — o resultado é uma fronteira, e ela fica no acaso na faixa de orçamento que interessa.

Duas descobertas secundárias que condicionam esse diagnóstico: com a agregação a cada 20 eventos, cada item recebe em média **1,016** deltas por rodada, de modo que **DP central não dilui ruído** e iguala DP local; e o `C = 0,40` usado na primeira rodada era a principal fonte de perda atribuída à privacidade — recalibrado no p95 das contribuições, o clipping passa a custar 2,4% (relaxado) e a melhorar o HR em 8,3% (estrito).

---

## 5. Dados e splits

### 5.1 Split atual (10-10-80)

| Conjunto | Eventos | Uso |
|---|---|---|
| Treino batch | 459.657 | `init_global_model` + `train_batch` |
| Validação | 459.657 | busca de hiperparâmetros |
| Teste | 3.677.261 | avaliação out-of-sample (nunca usada no tuning) |

Os números correspondem ao conjunto após o filtro de nota 5: 4.596.577 interações no total, de 32 milhões de avaliações originais. O arredondamento das proporções deixa as duas últimas fora dos três conjuntos.

Caches: `datasets/ml-32m.pkl` (FISGD) e `datasets/ml-32m-isgd.pkl` (ISGD).
Caches antigos preservados: `datasets/ml-32m-20-80-0.pkl` e `datasets/ml-32m-isgd-20-80-0.pkl` (919.315 treino / 3.677.261 validação).

### 5.2 Características das janelas

| Métrica | Validação (459k) | Teste (3,67M) |
|---|---|---|
| Usuários | 14.628 | 146.787 |
| Usuários frios | 98% | 99,9% |
| Itens no início | 1.622 → catálogo 3.223 | 3.223 → catálogo 35.049 |
| Interações com itens do treino | 69,05% | 33,3% |
| Baseline aleatório HR@20 | 0,007630 | 0,002256 |

O catálogo cresce **11x** da validação para o teste. Esse é o fator que domina a comparação entre os regimes.

---

## 6. Etapa 1 — Correção e otimização do código (concluída)

### 6.1 O problema

O FISGD produzia HR@20 ≈ **0,005** na janela de 3,67M — próximo do aleatório (0,00226). Na janela de 459k, a mesma configuração produzia 0,0508. A falha era **silenciosa**: sem erro, sem NaN no log.

### 6.2 Diagnóstico

O CSV antigo (`logs/fisgd_grid/grid_results_opt.csv`) mostrou que, na janela de 3,67M, o HR era **insensível à frequência de agregação**:

| `aggregations` | Intervalo efetivo | HR@20 |
|---|---|---|
| 1 | sem agregação | 0,005151 |
| 5.000 | 735 | 0,005351 |
| 17.000 | 216 | 0,005348 |
| 136.000 | 27 | 0,005349 |

Na janela de 459k, ao contrário, a frequência importava muito (`agg=20` → 0,0132; `agg=5000` → 0,0508).

### 6.3 Causa raiz (confirmada por A/B)

Teste controlado em 200k eventos, `D=180, reg=0,7, lr=0,55, iter=10`, `agg=1` (isolando o update online):

| | `new` (com guardas) | `legacy` (sem guardas) |
|---|---|---|
| HR@20 | 0,00759 | 0,006575 |
| NDCG@20 | 0,00296 | 0,001905 |
| Usuários não-finitos | **0** | **7.178** |
| Itens globais não-finitos | **0** | **3.213** |
| Pares locais não-finitos | **0** / 200.000 | **189.748** / 200.000 (**94,9%**) |

Cadeia causal:

1. `lr=0,55` com `iter=10` provoca **overflow** em streams longos.
2. Sem guardas, o overflow vira NaN e contamina o vetor global.
3. A agregação antiga **escrevia o vetor global em todo cliente** que possuísse o item, espalhando o NaN para 94,9% dos pares locais.
4. Com o modelo inteiro NaN, a frequência de agregação deixa de importar — daí o HR plano em ~0,005.

### 6.4 Mudanças aplicadas

| # | Arquivo / função | Mudança | Natureza |
|---|---|---|---|
| 1 | `aggregate_deltas` | removido o broadcast do vetor global para as cópias locais; rebase agora usa a **própria cópia local** do cliente | **comportamento** |
| 2 | `collect_client_deltas` | campo `uid` adicionado ao delta (necessário para o rebase) | suporte |
| 3 | `apply_gradient_updates` | `safe_vector` (rejeita NaN/inf, limita norma a 10) + quebra em `error` não-finito | **comportamento** |
| 4 | `aggregate_deltas` | descarta deltas não-finitos; valida o novo vetor global | **comportamento** |
| 5 | `incremental_phase` | novo parâmetro `seen_history` (máscara de itens do treino batch) | métrica |
| 6 | `incremental_phase` | snapshot de agregação atualizado só nas linhas alteradas | performance (bit a bit idêntico) |
| 7 | `fisgd_optimized.py` | `evaluate_hit_cached` (matriz pré-construída + `argpartition`) | performance (bit a bit idêntico) |
| 8 | `moving_average` | corrigido o cálculo de janela | correção |
| 9 | logging | PID no formato; `progress_interval` importado | observabilidade |

**O design conceitual não mudou:** usuários do batch continuam sendo descartados, o modelo continua personalizado por cliente, `reg` continua único (sem separar `reg_u`/`reg_v`). O que mudou foi a **implementação efetiva** — o código antigo não implementava o design que dizia implementar.

### 6.5 Verificações de equivalência

Ambas as otimizações foram validadas bit a bit na validação:

| Verificação | HR@20 | NDCG@20 | Tempo |
|---|---|---|---|
| Grid (código antigo de avaliação) | 0,062586 | 0,024891 | — |
| Holdout (`argpartition`) | 0,0625858 | 0,0248906 | — |
| Agregação: rebuild total | 0,0625858 | 0,0248906 | 524 s |
| Agregação: refresh incremental | 0,0625858 | 0,0248906 | **207 s** |

Mesmos 28.768 hits em 459.657 eventos. A otimização da agregação deixou a validação **2,5x mais rápida**.

---

## 7. Etapa 2 — Busca de hiperparâmetros (concluída)

### 7.1 Desenho

- Grid adaptativo em **6 estágios**, **121 configurações** de FISGD.
- Todas avaliadas na mesma janela de validação (459.657 eventos).
- Seed única: 42.
- Logs: `logs/fisgd_grid/grid_results_opt_10-10-80.csv` e `logs/fisgd_grid/fisgd_grid.log`.
- Resultado: 121/121 `ok`, sem falhas, sem NaN/inf.

### 7.2 Convergência

| Hiperparâmetro | Ótimo encontrado |
|---|---|
| `hidden_dim` | 200 (ótimo interior) |
| `reg` | 0,395–0,40 (platô) |
| `lr` | 0,12–0,13 (platô) |
| `iter` | 8 (ótimo interior) |
| `b_iter` | 1 (1 → 0,062586; 2 → 0,062046; 3 → 0,062025) |
| `aggregations` | platô de 24k a 96k |

### 7.3 Melhores configurações de FISGD

| Config | HR@20 | NDCG@20 | Custo por config (validação) |
|---|---|---|---|
| `agg=64.000` (máximo bruto) | 0,062812 | 0,025004 | ~1.295 s |
| `agg=24.000` (**recomendada**) | 0,062586 | 0,024891 | ~670 s |

A recomendação é a de `agg=24.000`: a diferença para o máximo é de ~0,6 erro padrão e o custo é metade.

### 7.4 Baseline ISGD (mascarado, protocolo justo)

O `isgd_grid.py` foi ajustado para `MASK_TRAIN_HISTORY = True` e `seen_online` semeado com `train_data`, igualando o protocolo do FISGD. Resultados em `logs/isgd_grid/grid_results_masked.csv` (5 configs).

| Config | HR@20 | NDCG@20 |
|---|---|---|
| `D=180, reg=0,475, lr=0,11, iter=8` | **0,057504** | **0,023105** |

A máscara mudou pouco em relação ao ISGD sem máscara (0,057467), porque 98% dos usuários da validação são frios.

### 7.5 Comparação na validação

| Modelo | HR@20 | NDCG@20 |
|---|---|---|
| FISGD (`agg=24.000`) | **0,062586** | **0,024891** |
| ISGD (mascarado) | 0,057504 | 0,023105 |
| Aleatório | 0,007630 | — |

FISGD **+8,83% HR** e **+7,73% NDCG**. Lift sobre aleatório: 8,2x.

**Ressalva metodológica:** a seleção entre 121 configs numa única validação introduz viés otimista. O número honesto a reportar é **≈ 0,062 ± 0,001**, não 0,062812.

---

## 8. Etapa 3 — Avaliação out-of-sample (concluída)

### 8.1 O artefato de `aggregations`

`aggregations` é o **número de rodadas**, não um intervalo. Logo o intervalo efetivo é `n / aggregations`:

- validação: `459.657 / 24.000` → **20 eventos**;
- teste: `3.677.261 / 24.000` → **154 eventos**.

Aplicar `24.000` na janela de teste sincroniza **8x menos** do que o otimizado. Para preservar o comportamento, o valor correto no teste é `3.677.261 / 20 = 183.864`.

**Recomendação para o relatório:** reportar sempre o **intervalo efetivo**, nunca o valor bruto de `aggregations`, porque ele não é invariante ao tamanho da janela. Alternativa: reparametrizar como `aggregation_interval`.

### 8.2 Resultados no teste completo (3.677.261 eventos)

| Execução | HR@20 | NDCG@20 | Tempo |
|---|---|---|---|
| ISGD | **0,052007** | **0,023057** | 3.706 s (61,8 min) |
| FISGD `agg=183.864` (intervalo 20) | 0,048867 | 0,021026 | 3.754 s (62,6 min) |
| FISGD `agg=24.000` (intervalo 154) | 0,045276 | 0,019131 | 9.033 s (150,6 min) |
| Aleatório | 0,002256 | — | — |

- A correção do intervalo recuperou **+7,9%** (`0,045276 → 0,048867`).
- Mesmo corrigido, o FISGD fica **−6,0% HR** e **−8,8% NDCG** abaixo do ISGD.
- Lift sobre aleatório: FISGD 21,7x; ISGD 23,1x.
- Logs íntegros: sem NaN, sem erro, catálogo final 35.049 itens.

### 8.3 Controle 20-80-0 (batch dobrado)

Para isolar o efeito do tamanho do treino batch: 919.315 eventos de treino, 3.677.261 incrementais, mesmos hiperparâmetros.

| Modelo | HR@20 | NDCG@20 | Tempo |
|---|---|---|---|
| ISGD | **0,052199** | **0,023090** | 3.941 s |
| FISGD (intervalo 20) | 0,048810 | 0,020979 | 5.367 s |

Dobrar o batch mudou o FISGD em **−0,1%** e o ISGD em **+0,4%**. Com 99,9% de usuários frios, quem decide é o aprendizado online.

### 8.4 Consolidado dos três regimes

| Regime | Catálogo | FISGD | ISGD | Vencedor |
|---|---|---|---|---|
| Validação 10-10-80 (459k) | 3,2k | **0,062586** | 0,057504 | FISGD +8,8% |
| Teste 10-10-80 (3,67M) | 35k | 0,048867 | **0,052007** | ISGD +6,0% |
| 20-80-0 (3,67M) | 35k | 0,048810 | **0,052199** | ISGD +6,5% |

**Conclusão:** a vantagem do FISGD é **dependente de regime**. Aparece com catálogo pequeno e se inverte com catálogo grande. O ISGD é mais robusto à mudança de regime.

---

## 9. Etapa 4 — Fase de privacidade (em andamento)

### 9.1 Estado do código

| Item | Estado |
|---|---|
| `privatize_delta(delta, clip_norm, noise_scale)` | **existe, mas nunca é chamada** |
| `DP_CLIP_NORM = 1.0`, `DP_NOISE_SCALE = 0.1` | definidos, sem uso |
| Comentário "server sees only anonymous, clipped and noisy updates" | **aspiracional, não implementado** |
| `uid` em `client_deltas` | servidor vê a identidade do cliente |

Ou seja: **no início desta fase o FISGD não tinha privacidade nenhuma**. O que foi implementado depois está na seção 10.1.

### 9.2 Fase 0 — Calibração (concluída)

Objetivo: calibrar o clipping a partir dos dados, não por chute.

Execução: validação completa (459.657 eventos), config ótima, intervalo 20 (`aggregations = 22.983`), 163 s.

**Distribuição da norma do delta do cliente:**

| Estatística | `‖delta‖` |
|---|---|
| média | 0,0941 |
| p50 | 0,0467 |
| p90 | 0,2539 |
| p95 | 0,3948 |
| p99 | 0,5342 |
| máximo | 0,6626 |

**Norma do update agregado por item:**

| Estatística | `‖agg‖` |
|---|---|
| p50 | 0,0464 |
| p90 | 0,2479 |
| p99 | 0,5308 |
| máximo | 0,6626 |

**Tamanho do grupo de agregação (clientes por item por rodada):**

| Estatística | Valor |
|---|---|
| média | **1,016** |
| p50 | 1 |
| p90 | 1 |
| máximo | 20 |

**Soma dos pesos de atividade por item por rodada (`Σ n_u`):**

| Estatística | Valor |
|---|---|
| média | **7,887** |
| p50 | 7 |
| p90 | 17 |
| máximo | 20 |

`Σ n_u` não é o número de clientes: é a soma das interações dos contribuintes na rodada. Por isso sua média (7,9) é bem maior que a do grupo de clientes (1,016). Esse é o divisor usado pela média ponderada do FISGD e a razão pela qual substituí-lo por uma constante pública altera a escala do passo (seção 9.7).

### 9.3 Três descobertas que mudam o plano

**(a) `DP_CLIP_NORM = 1,0` nunca clipa nada.** O maior delta observado é 0,6626. O clipping atual é inócuo.

**(b) O grupo de agregação tem tamanho ≈ 1.** Com intervalo de 20 eventos, quase todo item recebe **um único** delta por rodada. Consequência: **DP central não dilui ruído nenhum** nesse regime — a vantagem `√k` exige `k > 1`. A comparação local × central com intervalo 20 é, na prática, uma comparação nula.

**(c) O intervalo de agregação é o que cria a diluição.** Para central DP valer a pena, é preciso agregar mais grosso. Logo, **o intervalo precisa entrar como eixo do experimento**, não ficar fixo em 20.

### 9.4 Contabilidade de ε (definição formal de Dwork)

O alvo é a DP formal, `(ε, δ)`-DP no sentido de Dwork: um mecanismo aleatório `M` é `(ε, δ)`-DP se, para todo par de datasets vizinhos `D, D'` e todo `S ⊆ Range(M)`,

```
Pr[M(D) ∈ S]  ≤  e^ε · Pr[M(D') ∈ S]  +  δ
```

O mecanismo planejado é o **gaussiano** com clipping: `M(D) = f(D) + N(0, σ²C²)`, onde `C` é a sensibilidade (garantida pelo clipping) e `σ` o multiplicador de ruído. A contabilidade usa **RDP**:

- sensibilidade de um release = `C`;
- `ε_RDP(α)` por release = `α / (2σ²)` — **independe de C**;
- composição aditiva em `T` releases → `T · α / (2σ²)`;
- conversão: `ε = min_α [ T·α/(2σ²) + ln(1/δ)/(α−1) ]`.

#### Unidade de privacidade e o valor correto de `T`

`T` é o número de **releases em que o usuário aparece**, não o número de rodadas. Como cada evento `(u, i)` gera um delta para o item `i`, um usuário com `E` eventos aparece em até `E` releases (uma por item tocado). Logo `T ≈ E`.

| Janela | Eventos | Usuários | `E` médio | p50 | p99 | **máx** |
|---|---|---|---|---|---|---|
| Validação | 459.657 | 14.628 | 31,4 | 21 | 160 | **379** |
| Teste | 3.677.261 | 146.787 | 25,1 | 14 | 177 | **5.525** |

> Correção registrada: numa versão anterior eu usei `T` = rodadas por usuário (máx. 111). Isso **subestimava** a composição. O valor correto para DP de usuário é `E`, e no teste chega a 5.525.

#### ε resultante (δ = 1e-5)

| σ | val média (31) | val p99 (160) | val máx (379) | teste média (25) | teste p99 (177) | **teste máx (5.525)** |
|---|---|---|---|---|---|---|
| 0,5 | 116,0 | 446,1 | 948,9 | 98,0 | 488,6 | 12.270,1 |
| 1 | 42,5 | 143,0 | 282,9 | 36,5 | 155,8 | 3.153,9 |
| 2 | 17,4 | 51,5 | 94,1 | 15,1 | 55,8 | 874,8 |
| 4 | 7,7 | 20,8 | 35,2 | 7,0 | 22,4 | 261,9 |
| 8 | 3,6 | 8,8 | 14,6 | 3,2 | 9,4 | 87,8 |
| 16 | 1,7 | 4,1 | 6,7 | 1,5 | 4,4 | 33,1 |
| 24 | 1,1 | 2,7 | 4,3 | 1,0 | 2,9 | 20,1 |
| 50 | 0,5 | 1,3 | 2,0 | 0,5 | 1,3 | 8,3 |
| 100 | 0,3 | 0,6 | 1,0 | 0,2 | 0,7 | 3,9 |
| 200 | 0,1 | 0,3 | 0,5 | 0,1 | 0,3 | 1,9 |
| 400 | 0,1 | 0,2 | 0,2 | 0,1 | 0,2 | 0,9 |

**Leitura:** para `ε = 1` no usuário mais pesado do teste, seria preciso `σ ≈ 400`. Com `C ≈ 0,4`, isso é ruído de desvio `160` contra um delta de norma `0,094` — cerca de **1.700x o sinal**. A utilidade colapsa muito antes.

#### Dois requisitos que a implementação precisa cumprir para a garantia valer

**(i) Normalização não pode ser dependente dos dados.** O código atual divide pelo `total_interacs` da rodada, que é uma quantidade sensível. Isso quebra a sensibilidade simples `Δ = C`. Para a garantia formal valer, é preciso dividir por uma constante pública (ou por um limitante fixo), não pela soma observada.

**(ii) O ruído precisa ser calibrado, não fixo.** O `privatize_delta` atual usa `noise_scale = 0,1` absoluto. Isso **não** satisfaz DP: a escala do ruído tem que ser `σ·C`, proporcional à sensibilidade. Além disso, a função **nunca é chamada**.

#### O que a garantia formal cobre — e o que não cobre

A DP formal acima protege o **conteúdo** do update (o quanto o vetor do item se desloca). Ela **não** protege o **padrão de participação**:

- o servidor recebe `(uid, item_id, delta)`; mesmo com ruído perfeito em `delta`, ele aprende que o usuário `u` tocou o item `i`;
- em recomendação, o conjunto de interações **é** o dado sensível;
- ruído no delta mascara a magnitude, não o fato.

Para proteger o conjunto de interações seria necessário **agregação segura** (o servidor vê só a soma), ou envio agregado por usuário com identidade de item oculta, ou *randomized response* no identificador do item. Nenhum desses está implementado.

**Formulação honesta para o relatório:** *"implementamos o mecanismo gaussiano com contabilidade RDP, fornecendo `(ε, δ)`-DP para o conteúdo do update do cliente sob agregador confiável (central) ou por mensagem (local). A garantia não cobre o padrão de participação; sem agregação segura, o servidor ainda aprende quais itens cada usuário tocou."*

**Isso não é fracasso do experimento — é um resultado.** A conclusão defensável é que **DP formal neste regime é inviável com esta arquitetura**, e o valor do trabalho está em quantificar a fronteira.

### 9.5 Sweep de σ na validação — primeira medição (concluída)

**Desenho.** Config fixa no ótimo (`D = 200`, `reg = 0,40`, `lr = 0,12`, `iter = 8`, `b_iter = 1`), intervalo 20 (22.983 agregações), `C = 0,40`, `δ = 1e-5`, seed do modelo 42. 18 execuções: baseline, só clipping e σ × {local, central}.

**Resultados (HR@20 / NDCG@20):**

| σ | local | central | ε médio | ε máx |
|---|---|---|---|---|
| 0 (baseline) | 0,062586 / 0,024891 | — | ∞ | ∞ |
| clipping só | — | 0,050847 / 0,019972 | ∞ | ∞ |
| 0,001 | 0,042510 / 0,015869 | 0,042871 / 0,016081 | 1,7 × 10⁷ | 2,1 × 10⁸ |
| 0,002 | 0,034286 / 0,012525 | 0,035274 / 0,012939 | 4,3 × 10⁶ | 5,2 × 10⁷ |
| 0,005 | 0,023365 / 0,008304 | 0,024094 / 0,008679 | 6,9 × 10⁵ | 8,3 × 10⁶ |
| 0,01 | 0,017167 / 0,005954 | 0,017028 / 0,006118 | 1,7 × 10⁵ | 2,1 × 10⁶ |
| 0,02 | 0,013045 / 0,004493 | 0,012444 / 0,004479 | 4,3 × 10⁴ | 5,2 × 10⁵ |
| 0,05 | 0,010651 / 0,003715 | 0,009870 / 0,003561 | 7,0 × 10³ | 8,3 × 10⁴ |
| 0,5 | 0,024805 / 0,009055 | 0,024553 / 0,008934 | 117 | 949 |
| 1,0 | 0,018564 / 0,006624 | 0,018566 / 0,006595 | 43 | 283 |

Tempos de 272–384 s por execução; a diferença entre local e central reflete contenção de CPU (as curvas do teste rodavam em paralelo), não custo do mecanismo.

**Quatro leituras.**

**(a) O clipping custa 19% sozinho.** Sem ruído nenhum, `C = 0,40` derruba o HR de 0,062586 para 0,050847. O clipping atinge justamente os updates grandes, que são os informativos. `C = 0,40` é agressivo demais: o p99 medido é 0,53 e o máximo 0,66. Um `C` acima do máximo tornaria o clipping inativo e isolaria o efeito do ruído.

**(b) Local ≈ central em todos os σ.** A diferença máxima é 3,1% (σ = 0,005), sem sinal consistente. Confirma a previsão da seção 9.3(b): com grupo de agregação ≈ 1, DP central não dilui nada. A comparação local × central só ganha conteúdo no eixo do intervalo.

**(c) A curva NÃO é monotônica em σ.** Cai de 0,0626 até um mínimo de 0,0107 em σ = 0,05 e **volta a subir** para 0,0248 em σ = 0,5, recuando para 0,0186 em σ = 1,0.

**(d) O acaso correto é 0,0091, não 0,0076.** Como o catálogo cresce de 0 a 3.072 durante a validação, a chance varia evento a evento. Medido: média de `20/N_t` ao longo do stream = 0,00895 (0,00911 com máscara de vistos); `20/3072` no catálogo final = 0,0062. O valor 0,0076 usado antes estava subestimado. Com a referência correta, σ = 0,05 é **praticamente acaso** (1,2×) e σ = 0,5 fica **2,7× acima do acaso**.

**Controle de seed do ruído (σ = 0,5).** Como os números aleatórios são comuns entre σ, era preciso descartar que o retorno fosse sorte da sequência:

| Seed do ruído | HR | cosseno com o treinado | norma média | cos × norma |
|---|---|---|---|---|
| 42 | 0,024553 | 0,305 | 6,193 | 1,89 |
| 7 | 0,025082 | 0,303 | 6,191 | 1,88 |
| 123 | 0,024762 | 0,306 | 6,202 | 1,90 |

Variação de ±1% com o mesmo mecanismo. **O retorno é real e reprodutível**, não loteria de seed.

**Mecanismo medido.** O HR não segue σ, segue a componente do vetor de item na direção aprendida, `cos × ‖q‖`:

| σ | cosseno com o treinado | norma média | cos × norma | HR |
|---|---|---|---|---|
| 0 (treinado) | 1,000 | 0,79 | 0,79 | 0,0626 |
| 0,02 | 0,953 | 0,79 | 0,76 | 0,0124 |
| 0,5 | 0,305 | 6,19 | 1,89 | 0,0246 |

Duas forças opostas: o ruído **derruba o cosseno** (perda de informação) e **infla a norma** (ganho sobre o sinal residual). Até σ ≈ 0,05 a primeira vence; depois a segunda vence e a componente útil chega a **1,89**, maior que a do próprio modelo treinado (0,79). É isso que produz o mínimo e o retorno.

**Fragilidade do ranking.** Em σ = 0,02 o vetor final é 95% idêntico ao treinado e o HR já caiu 80%. O ranking aprendido tem margens muito pequenas. Isso também explica o achado colateral: **popularidade simples obtém HR 0,126 contra 0,063 do FISGD** na validação. Não é um efeito de DP, mas precisa ser registrado — o modelo entrega metade de um ranker de popularidade nesta janela.

**Região de transição (medida).**

| σ | cosseno com o treinado | norma média | cos × norma | HR |
|---|---|---|---|---|
| 0 (treinado) | 1,000 | 0,79 | 0,79 | 0,0626 |
| 0,01 | 0,954 | 0,79 | 0,757 | 0,0170 |
| 0,02 | 0,953 | 0,79 | 0,757 | 0,0124 |
| 0,05 | 0,939 | 0,80 | 0,755 | 0,0099 |
| 0,1 | 0,879 | 0,85 | 0,749 | 0,0092 |
| **0,2** | 0,633 | 1,12 | 0,707 | **0,0086** (mínimo) |
| **0,3** | 0,360 | **5,27** | 1,90 | 0,0233 |
| 0,4 | 0,341 | 5,82 | **1,98** | **0,0265** (máximo) |
| 0,5 | 0,305 | 6,19 | 1,89 | 0,0246 |
| 1,0 | — | — | — | 0,0186 |

**Leitura.** A transição é **abrupta entre σ = 0,2 e 0,3**: a norma salta de 1,12 para 5,27 (fator 4,7) e o cosseno cai de 0,63 para 0,36 no mesmo intervalo. O comportamento é de **bistabilidade**:

- **Regime I (σ ≤ 0,2):** o aprendizado cancela o ruído. A norma fica ~1, o cosseno cai devagar e `cos × norma` fica ~0,75. O HR acompanha a queda do cosseno até o mínimo em σ = 0,2 (**0,0086, abaixo do acaso 0,0091** — o ruído não só apaga o sinal, ele o inverte levemente).
- **Regime II (σ ≥ 0,3):** o ruído vence. A norma é inflada até o cap de 10 (4,4% dos itens em σ = 0,3; 13,9% em σ = 0,5), o cosseno desaba mas a componente útil `cos × norma` salta para ~1,9–2,0 — **2,5× a do modelo treinado**. O HR se recupera para 0,0233–0,0265.
- Acima de σ = 0,4 o cosseno continua caindo e a componente útil satura, então o HR decai (0,0246 em 0,5; 0,0186 em 1,0).

O ponto de operação "melhor" em HR da fronteira inteira é **σ = 0,4, com ε ≈ 169** (média; 1.418 no usuário mais pesado) e HR 0,0265 — 42% do baseline. O ponto σ = 0,05, aparentemente mais "seguro", é pior em utilidade **e** tem ε ≈ 7.000. A fronteira, portanto, **não é monotônica nem em HR nem em ε**: os melhores compromissos estão no regime de ruído alto.

### 9.6 Duas hipóteses de ameaça (desenho final)

A medição mostrou que **a normalização por item é estrutural**: qualquer divisor público constante custa ≥50% do HR mesmo sem ruído (seção 9.7). Em vez de forçar um único mecanismo, o trabalho passa a comparar **duas hipóteses de ameaça explícitas**.

| | **Relaxado** | **Estrito** |
|---|---|---|
| Agregação | média ponderada pela atividade | soma dos deltas por cliente |
| Divisor | `Σn` observado, **tratado como público** | constante pública `B = 1` |
| Sensibilidade do release | `C / Σn` (condicionada) | `C` |
| Ruído adicionado | `σC / Σn` | `σC` |
| ε (RDP) | `α / (2σ²)` | `α / (2σ²)` — **idêntico** |
| Hipótese extra | a soma dos pesos por item é conhecida do servidor | nenhuma além do clipping |

**Por que o ε é o mesmo:** em ambos o ruído e a sensibilidade são divididos pelo mesmo fator (`Σn` no relaxado, `1` no estrito), então a razão ruído/sensibilidade é `σ` nos dois. Comparar as duas curvas no eixo ε é, portanto, uma comparação honesta: **mesmo orçamento, hipóteses diferentes, utilidades diferentes**.

**O que o relaxado realmente afirma:** para dois datasets vizinhos que diferem apenas nos *valores* de um usuário, mantendo o mesmo padrão de participação, `Σn` é constante e dividir por ele é pós-processamento legítimo. Isso é coerente com o que o sistema já expõe (o servidor recebe `uid` e vê quem participou), mas **não** é DP de usuário no sentido add/remove. Precisa ser dito exatamente assim.

**Calibração de `C` por modo.** O limiar tem que limitar o que o cliente realmente envia, e isso difere entre os modos:

| Modo | Contribuição enviada | p50 | p95 | máx |
|---|---|---|---|---|
| relaxado | `n · δ` | 0,39 | **2,50** | 12,6 |
| estrito | `δ` | 3,59 | **4,38** | 10,8 |

Usar `C = 0,40` nos dois puniria o relaxado de forma desproporcional (cliparia a maior parte das contribuições). Por isso `C` é fixado no p95 de **cada** modo: `C = 2,50` no relaxado e `C = 4,38` no estrito.

### 9.7 Decomposição do custo da privacidade (concluída)

**Desenho.** 36 execuções na validação (18 por modo), config fixa (`D = 200`, `reg = 0,40`, `lr = 0,12`, `iter = 8`), intervalo 20 (22.983 agregações), seed 42, `δ = 10⁻⁵`. Resultados consolidados em `logs/fisgd_dp/dp_results_10-10-80_validation_by_mode.csv`.

**Custo acumulado, relativo ao modelo sem DP** (colunas local e central agregadas; ver CSV para os valores por placement):

| Etapa | Relaxado | Estrito |
|---|---|---|
| sem DP (média ponderada) | 0,062549 (100%) | 0,062549 (100%) |
| normalização DP-válida | 0,062549 (100%) | **0,029679 (47,5%)** |
| + clipping calibrado | 0,061063 (97,6%) | 0,032128 (51,4%) |
| + ruído σ = 0,01 | 0,011102 (17,7%) | 0,033582 (53,7%) |
| + ruído σ = 0,05 | 0,008928 (14,3%) | 0,023722 (37,9%) |
| + ruído σ = 0,5 | 0,011931 (19,1%) | 0,009122 (14,6%) |
| acaso medido | 0,0091 (14,5%) | 0,0091 (14,5%) |

**Três conclusões.**

**(a) Na validação, o custo da validade formal é −52,5% e ocorre antes de qualquer ruído.** Trocar a média ponderada por soma com divisor público reduz o HR de 0,0625 para 0,0297. Esse é o preço de tornar a garantia formal aplicável, e ele é pago inteiramente na normalização — não no ruído. A confirmação no 20-80 (seção 9.8) mostra que esse custo **não se repete** quando o treino batch domina a janela.

**(b) Com `C` calibrado, o clipping deixa de ser um custo relevante.** No relaxado, o clipping custa 2,4% (era 19% com `C = 0,40`). No estrito, o clipping *melhora* o HR em 8,3% (0,0297 → 0,0321), porque regulariza um modelo que, sem ele, opera com passos grandes demais. A conclusão prática é que o `C = 0,40` usado inicialmente era o principal responsável pela perda atribuída à privacidade.

**(c) As duas fronteiras se cruzam.** Comparação no mesmo `σ` — e, portanto, no mesmo `ε`, já que `ε` depende apenas de `σ`:

| σ | ε (média) | relaxado | estrito |
|---|---|---|---|
| 0,001 | 1,7 × 10⁷ | **0,0358** | 0,0321 |
| 0,002 | 4,3 × 10⁶ | 0,0253 | **0,0327** |
| 0,005 | 6,9 × 10⁵ | 0,0151 | **0,0334** |
| 0,01 | 1,7 × 10⁵ | 0,0111 | **0,0336** |
| 0,02 | 4,3 × 10⁴ | 0,0093 | **0,0325** |
| 0,05 | 7,0 × 10³ | 0,0089 | **0,0237** |
| 0,5 | 117 | **0,0119** | 0,0091 |
| 1,0 | 43 | **0,0108** | 0,0088 |

O estrito domina a faixa intermediária (ε entre 10³ e 10⁶), com até 3,5× o HR do relaxado. O relaxado vence apenas nos extremos: com ruído desprezível (ε ≈ 10⁷) e no ponto em que ambos já estão no acaso (ε ≤ 10²), onde a diferença não tem significado operacional.

**Uma ressalva necessária sobre a robustez do estrito.** O platô em ~0,033 não deve ser lido como "mais resistente a ruído" em sentido forte. No estrito a agregação soma os `δ` sem divisão; nos itens com `k > 1` o passo é `k` vezes maior, e os vetores saturam no limite de norma 10. Os deltas passam a ter norma ≈ 3,6, contra ≈ 0,05 no relaxado. Um modelo saturado é **insensível** a perturbações — a curva fica plana porque o modelo já opera longe do ótimo, não porque o ruído seja inofensivo. Essa insensibilidade é o que explica o platô, e na validação ela vem acompanhada de um baseline 52,5% menor.

**Em nenhum ponto com ε ≤ 10³ a DP formal se sustenta.** Abaixo desse limiar, ambas as curvas estão no nível do acaso (≤ 0,012 contra 0,0091). O único ponto com HR superior a 2× o acaso e ao mesmo tempo com algum orçamento declarado está em ε ≈ 7 × 10³ (estrito, σ = 0,05, HR 0,0237) — um orçamento que, na prática, não protege nada.

**Local × central.** As diferenças chegam a 11,5% no modo relaxado e a 2,6% no estrito, sem vantagem consistente para nenhum dos dois placements entre os modos. Como `k > 1` em apenas ~10% das rodadas, o efeito esperado — central com `√k` menos ruído — é pequeno e não se distingue com uma única seed. Confirma a previsão de 1.3.5: com `k ≈ 1`, DP central não dilui ruído. A comparação só ganha conteúdo no eixo do intervalo (20 / 200 / 2.000), ainda pendente.

**Figuras.**

| Arquivo | Conteúdo |
|---|---|
| `graficos/dp_hr_vs_sigma_2modes_10-10-80_validation.png` | HR × σ, quatro curvas |
| `graficos/dp_ndcg_vs_sigma_2modes_10-10-80_validation.png` | NDCG × σ |
| `graficos/dp_frontier_2modes_10-10-80_validation.png` | **HR × ε**, as duas fronteiras |

### 9.8 Confirmação na janela 20-80 (concluída)

A confirmação foi feita na janela de 3.677.261 eventos do split 20-80, com 919.315 eventos de treino, `aggregations = 183.864` e a mesma configuração. Foram medidos quatro pontos: os dois baselines sem DP e o modo estrito com σ = 0,01 e σ = 0,05.

| Configuração | HR@20 | NDCG@20 | ε médio | ε máximo |
|---|---|---|---|---|
| relaxado, sem DP | 0,048810 | 0,020979 | ∞ | ∞ |
| estrito, sem DP | 0,049412 | 0,021179 | ∞ | ∞ |
| estrito, σ = 0,01 | 0,004238 | 0,001609 | 1,4 × 10⁵ | 3,0 × 10⁷ |
| estrito, σ = 0,05 | 0,013191 | 0,006975 | 5,6 × 10³ | 1,2 × 10⁶ |
| acaso | 0,002256 | — | — | — |

**Três leituras.**

**(a) O custo da normalização válida não se replicou.** Na validação, o estrito perdia 52,5% já sem ruído. Na janela de 3,68M, os dois baselines são indistinguíveis: 0,0494 contra 0,0488, uma diferença de +1,2% a favor do estrito. A explicação provável é a composição da janela — com 99,9% de usuários frios, o modelo é dominado pelos vetores de item aprendidos no batch de 919 mil eventos, e a diferença na agregação incremental tem efeito pequeno. Na validação, em que o aprendizado incremental responde por mais do desempenho, a diferença aparece inteira. **Consequência:** nessa janela, o custo da DP é devido ao ruído, não à normalização.

**(b) O ruído continua não monotônico.** σ = 0,05 (HR 0,0132) supera σ = 0,01 (HR 0,0042) por um fator de 3,1, repetindo o padrão observado na validação. Mais ruído, melhor utilidade — o efeito de saturação descrito em 8.7.

**(c) O orçamento é maior nesta janela.** Para o mesmo σ, o ε médio fica próximo do da validação (5,6 mil contra 7,0 mil em σ = 0,05), mas o ε máximo cresce uma ordem de grandeza (1,2 milhão contra 83 mil), por causa do usuário com 5.525 eventos. É o efeito de cauda descrito em 1.4.

**Onde isso deixa a conclusão.** O ponto com maior HR e orçamento declarado é σ = 0,05: 0,0132, ou 5,8× o acaso, a ε ≈ 5,6 × 10³. A conclusão geral se mantém — não há ponto de operação com ε defensável —, mas o argumento de que "o custo da validade formal é metade da utilidade" vale **apenas para a validação** e precisa ser qualificado por regime. O modo relaxado com ruído não foi medido nesta janela; a comparação entre os dois modos sob ruído permanece restrita à validação.

---

## 10. Estado atual da fase de privacidade

### 10.1 Concluído

1. **`fisgd_dp.py`** — cópia de `fisgd_optimized.py` com camada de privacidade:
   - `PRIVACY` / `configure_privacy(placement, clip_norm, noise_scale, noise_fraction, divisor, weighted, normalize, seed)`;
   - RNG do ruído separado do seed do modelo;
   - ruído aplicado em `collect_client_deltas` (local) ou em `aggregate_deltas` (central);
   - **ruído calibrado**: desvio `σ·C`, não um valor absoluto;
   - **números aleatórios comuns**: o RNG do ruído é semeado igual em todos os σ, o que torna a curva σ uma comparação pareada;
   - **dois modos de agregação**: `relaxed` (média ponderada, `Σn` público) e `strict` (soma com divisor público);
   - `fisgd_optimized.py` **não foi tocado** — os resultados anteriores continuam reproduzíveis.

2. **`dp_sweep.py`** — driver resumível por `config_id`, com `--cache`, `--mode`, `--clip`, `--divisor`, CSVs por worker e log com PID.

3. **`dp_plot.py`** e **`dp_compare.py`** — consolidam os CSVs e geram os gráficos HR × σ, NDCG × σ e HR × ε, isolando ou comparando os dois modos.

4. **`dp_diag.py`** — mede, ao fim de cada run, a norma dos vetores de item, a fração no cap de 10, o cosseno com o vetor treinado e o HR por segmento do stream.

5. **`dp_calib.py`** — calibra `C` no p95 das contribuições de cada modo.

6. **Equivalência verificada**: com `placement='none'`, `clip=∞`, `noise=0` e `normalize='observed'` o módulo reproduz bit a bit `0,0625858 / 0,0248906` (com 24.000 agregações).

7. **Dois sweeps completos na validação** (36 runs): relaxado e estrito, com `C` calibrado por modo. Resultados e decomposição do custo na Seção 9.7.

8. **Confirmação na janela 20-80** (4 runs): os dois baselines e o modo estrito em σ = 0,01 e σ = 0,05. Resultados na Seção 9.8.

### 10.2 Pendente

1. **Eixo do intervalo** (20 / 200 / 2.000) — é o único lugar em que DP central pode ganhar de local, já que com intervalo 20 o grupo de agregação tem tamanho ≈ 1.

2. **Variante "rebase no cliente"** — para o servidor continuar cego. Hoje o `uid` vai no delta, então a afirmação de anonimato do código é falsa.

3. **Popularidade e viés de popularidade** — medir HR por faixa (head/mid/tail) nos dois modos, já que o relaxado pondera por atividade e o estrito não.

4. **Modo relaxado com ruído na janela 20-80** — não medido; a comparação entre os modos sob ruído permanece restrita à validação.

---

## 11. Plano da fase de privacidade

### 11.1 Decisões travadas

| Decisão | Escolha |
|---|---|
|---|---|
| Eixo principal | **Local DP × Central DP** |
| Evidência de privacidade | **ε formal apenas** (RDP, δ = 1e-5) |
| Confirmação final | **teste completo 3,67M** |
| Seeds | **seed única (42)** |
| Hiperparâmetros | fixos: `D=200, reg=0,40, lr=0,12, iter=8, b_iter=1` |
| Agregação | **dois modos**: `relaxed` (`Σn` público) e `strict` (divisor público) |
| Clipping | calibrado por modo no p95 das contribuições (`C = 2,50` / `C = 4,38`) |

### 11.2 Consequência da escolha "só ε formal"

A variante **"ruído em fração aleatória de itens"** não admite ε válido: subamostragem por *item* não protege *usuário*. Ela será mantida como **estudo de robustez/utilidade** ("quanto do HR depende da cabeça da distribuição?"), explicitamente rotulada como heurística, **não** como garantia de privacidade.

### 11.3 Onde o ruído entra

Para um item numa rodada, com `k` clientes contribuindo:

| | Contribuição por cliente | Ruído no update final |
|---|---|---|
| **Local** | `clip(contribuição, C) + N(0, σ²C²)` | soma de `k` ruídos → desvio `σC√k / divisor` |
| **Central** | `clip(contribuição, C)` | **um** ruído → desvio `σC / divisor` |

A contribuição é `nᵢ·δᵢ` no modo relaxado e `δᵢ` no estrito; o divisor é `Σnᵢ` (observado) no relaxado e `B = 1` (público) no estrito.

Central tem `√k` menos ruído. **Como `k ≈ 1` no intervalo 20, essa vantagem só aparece com intervalos maiores** — daí o eixo de intervalo.

### 11.4 Grade de experimentos (revisada após as medições)

| Eixo | Valores | Status |
|---|---|---|
| **A. σ × placement** | {0,001; 0,002; 0,005; 0,01; 0,02; 0,05; 0,5; 1,0} × {local, central} | **concluído** (18 runs, `C = 0,40`) |
| **A'. Transição** | σ ∈ {0,01; 0,02; 0,05; 0,1; 0,2; 0,3; 0,4} + `cos`/norma | **concluído** |
| **A''. Dois modos** | relaxado × estrito, `C` calibrado por modo, 18 runs cada | **concluído** (Seção 9.7) |
| **B. Intervalo de agregação** | {20, 200, 2.000} × placement | pendente (6 runs) |
| **C. Clipping** | já coberto pela calibração por modo | **concluído** |
| **D. Fração de itens** (heurística) | p ∈ {0,1; 0,25; 0,5; 0,75; 1,0} | opcional |
| **E. Supressão / quantização** | 2 mecanismos × 3 níveis | opcional |
| **F. Teste completo 20-80** | 2 baselines + estrito σ = 0,01 e 0,05 | **concluído** (Seção 9.8) |

**Mudança de desenho em relação ao plano original.** A grade original ia até σ = 50 para mostrar o "vão" entre o colapso da utilidade e o ε defensável. As medições mostraram que o vão já é evidente com σ ≤ 1, que a curva tem estrutura fina (mínimo em 0,05, retorno em 0,5) e que o `C` inicial era o principal confundidor. A prioridade passou a ser **calibrar `C`**, **separar as duas hipóteses de ameaça** e comparar as fronteiras no eixo ε.

**Custo.** Validação: ~5 min por run. Teste 20-80: ~1 h por run, serial.

### 11.5 Métricas por execução

| Categoria | Métricas |
|---|---|
| Utilidade | HR@20, NDCG@20, **HR por faixa de popularidade (head/mid/tail)** |
| Privacidade | ε formal (RDP, δ = 1e-5) |
| Custo | tempo total, ms/evento, tempo de agregação |
| Sanidade | contagem de não-finitos, divergência |

### 11.6 Entregáveis

- Curva de Pareto **HR × ε** (gráfico principal).
- HR × intervalo de agregação, mostrando onde central DP passa a valer.
- HR × fração de itens (uniforme vs estratificado por popularidade).
- Quebra head/mid/tail mostrando onde o ruído dói.
- Overhead de tempo × nível de ruído.
- Conclusão sobre viabilidade de DP neste regime.

---

## 12. Limitações e riscos

1. **Seed única.** A variância do ruído se confunde com a da inicialização. Mitigação: números aleatórios comuns entre σ. Os números serão reportados como **medições pontuais**, sem barra de erro; diferenças finas entre configs vizinhas não serão tratadas como significativas.
2. **Viés de seleção.** Os 121 configs foram escolhidos numa única validação → reportar ≈ 0,062 ± 0,001.
3. **`aggregations` não é invariante** ao tamanho da janela → reportar sempre o intervalo efetivo.
4. **Filtro de nota 5.** O pré-processamento mantém apenas avaliações com nota 5 (4,6 milhões das 32 milhões originais). Usuários e itens que só receberam notas menores desaparecem da base, e o cenário deixa de tratar qualquer interação como positiva. Os resultados valem para esse recorte de positivos fortes, e não para recomendação implícita em sentido amplo.
5. **DP formal provavelmente inviável** neste regime: `ε ≈ 1` exige `σ ≈ 400` para o usuário mais pesado do teste (`σ ≈ 50` para o usuário mediano) → o resultado será uma fronteira, não um ponto de operação.
6. **`uid` no delta** viola a premissa de anonimato → tratar com a variante "rebase no cliente".
7. **A garantia cobre o conteúdo do update, não o padrão de participação.** Sem agregação segura, o servidor aprende quais itens cada usuário tocou. Isso precisa estar explícito na conclusão.
8. **Normalização dependente dos dados** (`total_interacs`) quebra a sensibilidade `Δ = C` → exigir divisor constante para a garantia formal valer.
9. **Custo do FISGD.** Mesmo empatando em qualidade, ele é ~36% mais caro na janela de 80% (5.367 s vs 3.941 s), então precisaria de um argumento de privacidade/personalização para se justificar.

---

## 13. Arquivos relevantes

### Código

| Arquivo | Papel |
|---|---|
| `fisgd.py` | FISGD não otimizado |
| `fisgd_optimized.py` | FISGD de produção (usado pelo grid e pelos holdouts) |
| `fisgd_grid_opt.py` | driver do grid de FISGD |
| `isgd.py` | ISGD |
| `isgd_grid.py` | grid de ISGD (com `MASK_TRAIN_HISTORY`) |
| `params.py` | ratios 0,1 / 0,1 / 0,8; defaults sobrescritos pelos grids |
| `fisgd_dp.py` | FISGD com camada de privacidade (local / central) |
| `dp_sweep.py` | driver do sweep de privacidade, resumível |
| `dp_diag.py` | diagnóstico de norma/cosseno/segmentos por σ |
| `dp_plot.py` | consolida CSVs e gera os gráficos da fronteira |

### Resultados

| Arquivo | Conteúdo |
|---|---|
| `logs/fisgd_grid/grid_results_opt_10-10-80.csv` | 121 configs de FISGD (fonte do ranking) |
| `logs/isgd_grid/grid_results_masked.csv` | baseline ISGD mascarado (5 configs) |
| `logs/isgd_grid/grid_results.csv` | grid ISGD antigo (1.010 linhas) — histórico |
| `logs/fisgd_grid/grid_results_opt.csv` | resultados pré-correção — não comparáveis |
| `logs/fisgd/fisgd.log` | log padrão de FISGD (append, com PID) |
| `logs/fisgd_dp/` | **a criar** — resultados do sweep de privacidade |

### Scripts auxiliares (em `%TEMP%\opencode`)

| Script | Papel |
|---|---|
| `holdout_eval.py` | avaliação FISGD/ISGD na validação ou teste |
| `run_20_80_0.py` | execução no split 20-80-0 |
| `calib_deltas.py` | calibração das normas de delta (Fase 0) |
| `ab_numeric.py` | A/B das guardas numéricas |
| `run_fisgd_grid_10_10_80.py` | driver dos 6 estágios do grid |
| `compare_fisgd_isgd.py` | ranking e comparação final |

---

## 14. Comandos de reprodução

```powershell
# Grid de FISGD (6 estágios)
python C:\Users\Matt\AppData\Local\Temp\opencode\run_fisgd_grid_10_10_80.py

# Avaliação out-of-sample no teste completo
python C:\Users\Matt\AppData\Local\Temp\opencode\holdout_eval.py `
  --model fisgd --stream test --aggregations 183864 --tag fisgd-holdout

python C:\Users\Matt\AppData\Local\Temp\opencode\holdout_eval.py `
  --model isgd --stream test --tag isgd-holdout

# Split 20-80-0
python C:\Users\Matt\AppData\Local\Temp\opencode\run_20_80_0.py --model fisgd --aggregation-interval 20
python C:\Users\Matt\AppData\Local\Temp\opencode\run_20_80_0.py --model isgd

# Calibração de privacidade (Fase 0)
python C:\Users\Matt\AppData\Local\Temp\opencode\calib_deltas.py
```

---

## 15. Próximos passos imediatos

1. Fechar as duas fronteiras (relaxado e estrito) na validação — em execução.
2. Escrever a decomposição do custo da DP (Seção 9.7): normalização → clipping → ruído.
3. Rodar o eixo do intervalo de agregação (20 / 200 / 2.000) × placement.
4. Selecionar 3–4 pontos da fronteira e confirmar no teste completo do 20-80 (~4 h, serial).
5. Implementar a variante "rebase no cliente", para que o servidor não receba `uid`.
6. Consolidar curvas, conclusão e limitações.

---

## Referências

ABADI, M.; CHU, A.; GOODFELLOW, I.; McMAHAN, H. B.; MIRONOV, I.; TALWAR, K.; ZHANG, L. Deep learning with differential privacy. In: **ACM SIGSAC Conference on Computer and Communications Security (CCS)**, 2016. p. 308–318.

ADOMAVICIUS, G.; TUZHILIN, A. Toward the next generation of recommender systems: a survey of the state-of-the-art and possible extensions. **IEEE Transactions on Knowledge and Data Engineering**, v. 17, n. 6, p. 734–749, 2005.

AL-GHOSSEIN, M.; ABDESSALEM, T.; BARRÉ, A. A survey on stream-based recommender systems. **ACM Computing Surveys**, v. 54, n. 5, 2021.

AMMAD-UD-DIN, M.; IVANNIKOVA, E.; KHAN, S. A.; OYOMNO, W.; FU, Q.; TAN, K. E.; FLANAGAN, A. Federated collaborative filtering for privacy-preserving personalized recommendation system. **arXiv:1901.09888**, 2019.

BONAWITZ, K. et al. Practical secure aggregation for privacy-preserving machine learning. In: **ACM SIGSAC Conference on Computer and Communications Security (CCS)**, 2017. p. 1175–1191.

CHAI, D.; WANG, L.; CHEN, K.; YANG, Q. Secure federated matrix factorization. **IEEE Intelligent Systems**, v. 36, n. 5, p. 11–20, 2021.

CHEN, W.-N.; CHOQUETTE-CHOO, C. A.; KAIROUZ, P.; SURESH, A. T. The fundamental price of secure aggregation in differentially private federated learning. In: **International Conference on Machine Learning (ICML)**, 2022.

CREMONESI, P.; KOREN, Y.; TURRIN, R. Performance of recommender algorithms on top-N recommendation tasks. In: **ACM Conference on Recommender Systems (RecSys)**, 2010. p. 39–46.

DAWID, A. P. Statistical theory: the prequential approach. **Journal of the Royal Statistical Society: Series A**, v. 147, n. 2, p. 278–292, 1984.

DWORK, C.; ROTH, A. The algorithmic foundations of differential privacy. **Foundations and Trends in Theoretical Computer Science**, v. 9, n. 3–4, p. 211–407, 2014.

FRIEDMAN, A.; KNIJNENBURG, B. P.; VANHECKE, K.; MARTENS, L.; BERKOVSKY, S. Privacy aspects of recommender systems. In: RICCI, F.; ROKACH, L.; SHAPIRA, B. (eds.). **Recommender Systems Handbook**. Springer, 2015. cap. 19.

FUNK, S. **Netflix update: try this at home**. 2006.

GAMA, J.; RODRIGUES, P. P. Data stream processing. In: GAMA, J.; GABER, M. M. (eds.). **Learning from Data Streams: Processing Techniques in Sensor Networks**. Springer, 2007. p. 25–39.

GAMA, J.; ŽLIOBAITĖ, I.; BIFET, A.; PECHENIZKIY, M.; BOUCHACHIA, H. A survey on concept drift adaptation. **ACM Computing Surveys**, v. 46, n. 4, 2014.

HU, Y.; KOREN, Y.; VOLINSKY, C. Collaborative filtering for implicit feedback datasets. In: **IEEE International Conference on Data Mining (ICDM)**, 2008. p. 263–272.

JÄRVELIN, K.; KEKÄLÄINEN, J. Cumulated gain-based evaluation of IR techniques. **ACM Transactions on Information Systems**, v. 20, n. 4, p. 422–446, 2002.

KAIROUZ, P. et al. Advances and open problems in federated learning. **Foundations and Trends in Machine Learning**, v. 14, n. 1-2, p. 1-210, 2021.

KOREN, Y.; BELL, R.; VOLINSKY, C. Matrix factorization techniques for recommender systems. **Computer**, v. 42, n. 8, p. 30–37, 2009.

LI, Z.; LONG, G.; ZHOU, T. Federated recommendation with additive personalization. In: **International Conference on Learning Representations (ICLR)**, 2024.

McMAHAN, H. B.; MOORE, E.; RAMAGE, D.; HAMPSON, S.; ARCAS, B. A. y. Communication-efficient learning of deep networks from decentralized data. In: **International Conference on Artificial Intelligence and Statistics (AISTATS)**, 2017. p. 1273–1282.

McMAHAN, H. B.; RAMAGE, D.; TALWAR, K.; ZHANG, L. Learning differentially private recurrent language models. In: **International Conference on Learning Representations (ICLR)**, 2018.

MINTO, L.; HALLER, M.; HADDADI, H.; LIVSHITS, B. Stronger privacy for federated collaborative filtering with implicit feedback. In: **ACM Conference on Recommender Systems (RecSys)**, 2021. p. 342–350.

MIRONOV, I. Rényi differential privacy. In: **IEEE Computer Security Foundations Symposium (CSF)**, 2017.

MIRONOV, I.; TALWAR, K.; ZHANG, L. Rényi differential privacy of the sampled Gaussian mechanism. **arXiv:1908.10530**, 2019.

NIKOLAKOPOULOS, A. N.; KARYPIS, G. Boosting item-based collaborative filtering via nearly uncoupled random walks. **ACM Transactions on Knowledge Discovery from Data**, v. 14, n. 6, artigo 64, 2020.

SAYAPIN, A.; BALITSKIY, G.; BERSHATSKY, D.; KATRUTSA, A.; FROLOV, E.; FROLOV, A.; OSELEDETS, I.; KHARIN, V. Federated privacy-preserving collaborative filtering for on-device next app prediction. **User Modeling and User-Adapted Interaction**, v. 34, p. 1369–1398, 2024.

SCHEIN, A. I.; POPESCUL, A.; UNGAR, L. H.; PENNOCK, D. M. Methods and metrics for cold-start recommendations. In: **ACM SIGIR Conference on Research and Development in Information Retrieval**, 2002. p. 253–260.

SILVA, P.; VINAGRE, J.; GAMA, J. Towards federated learning: an overview of methods and applications. **Wiley Interdisciplinary Reviews: Data Mining and Knowledge Discovery**, v. 13, 2023.

STECK, H. Item popularity and recommendation accuracy. In: **ACM Conference on Recommender Systems (RecSys)**, 2011. p. 125–132.

TENSORFLOW FEDERATED. **tff.aggregators.DifferentiallyPrivateFactory**. Documentação, 2024.

VINAGRE, J.; JORGE, A. M.; GAMA, J. Fast incremental matrix factorization for recommendation with positive-only feedback. In: **Conference on User Modeling, Adaptation and Personalization (UMAP)**, 2014. p. 459–470.

YANG, Q.; LIU, Y.; CHEN, T.; TONG, Y. Federated machine learning: concept and applications. **ACM Transactions on Intelligent Systems and Technology**, v. 10, n. 2, 2019.

YI, J.; WU, F.; WU, C.; LIU, R.; SUN, G.; XIE, X. Efficient-FedRec: efficient federated learning framework for privacy-preserving news recommendation. In: **Conference on Empirical Methods in Natural Language Processing (EMNLP)**, 2021.

ZHANG, H.; LUO, F.; WU, J.; HE, X.; LI, Y. LightFR: lightweight federated recommendation with privacy-preserving matrix factorization. **arXiv:2206.11743**, 2023.

ZHANG, X.; CHEN, X.; HONG, M.; WU, Z. S.; YI, J. Understanding clipping for federated learning: convergence and client-level differential privacy. In: **International Conference on Machine Learning (ICML)**, 2022.
