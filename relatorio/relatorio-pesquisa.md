# Relatório de pesquisa — FISGD / ISGD em streaming federado

**Título do trabalho:** Stream-Based Recommender Systems: Escalabilidade e Privacidade em Aprendizado Federado
**Data:** 2026-11-23
**Repositório:** `stream-based-federated`

---

## 1. Introdução

(não é necessária ainda)

---

## 2. Fundamentação Teórica

Esta seção reúne os conceitos necessários para entender o trabalho. O problema estudado envolve três áreas distintas: sistemas de recomendação que aprendem de um fluxo de dados, aprendizado federado e privacidade diferencial. 

A seção 2.1 trata dos sistemas de recomendação em fluxo e de como eles são avaliados. A seção 2.2 apresenta o aprendizado federado e a agregação em cenários de filtragem colaborativa. A seção 2.3 introduz os conceitos fundamentais da privacidade diferencial e os principais mecanismos de proteção. A seção 2.4 apresenta os princípios usados para contabilizar o orçamento de privacidade em processos com várias liberações.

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

### 2.1 Sistemas de Recomendação

#### 2.1.1 Sistemas de Recomendação Baseados em Fluxo de Dados

Grande parte das pesquisas em Sistemas de Recomendação é desenvolvida considerando um cenário de treinamento em lote (batch). As interações são reunidas em um conjunto de dados e utilizadas para ajustar o modelo em etapas periódicas. Quando novas observações são disponibilizadas, elas podem ser incorporadas por meio de um novo ciclo de treinamento, frequentemente utilizando também parte do histórico acumulado [Al-Ghossein et al. 2021]. À medida que o volume de interações aumenta, esse procedimento tende a exigir mais tempo de processamento e memória, além de introduzir uma latência entre a ocorrência de uma interação e sua incorporação ao modelo [Gama and Rodrigues 2007, Al-Ghossein et al. 2021].

Em aplicações mais realistas, nas quais as interações chegam continuamente, os dados podem ser tratados como um fluxo de dados (data stream): uma sequência ordenada de eventos que deve ser processada à medida que os eventos são observados [Gama and Rodrigues 2007, Vinagre et al. 2014]. Nesse cenário, o modelo é atualizado de forma incremental, sem a necessidade de armazenar ou reprocessar todo o histórico de interações. O histórico bruto pode ser descartado após o processamento, enquanto os parâmetros do modelo e outras estatísticas são mantidos. Essa é a abordagem adotada pelos Sistemas de Recomendação Baseados em Fluxo de Dados (Stream-Based Recommender Systems, SBRS), que buscam aprender continuamente com uso controlado de memória [Al-Ghossein et al. 2021, Schmitt and Spinosa 2022].

O processamento em fluxo permite que o modelo incorpore rapidamente as interações mais recentes e acompanhe mudanças no comportamento dos usuários. Além disso, novos usuários e itens podem ser incluídos durante a execução, embora a ausência de histórico suficiente ainda gere o problema de cold start [Schein et al. 2002]. Em contrapartida, o modelo precisa aprender com cada evento no momento em que ele chega e pode não ter a oportunidade de revisitar observações anteriores. Também é necessário lidar com mudanças na distribuição dos dados e nas preferências dos usuários, fenômeno conhecido como concept drift [Gama et al. 2014].

Dessa maneira, o principal desafio dos sistemas de recomendação baseados em fluxo de dados é conciliar atualizações rápidas e uso limitado de memória com a manutenção da qualidade das recomendações ao longo do tempo [Gama and Rodrigues 2007, Al-Ghossein et al. 2021].

#### 2.1.2 Fatoração de Matrizes para Recomendação Incremental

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

#### 2.1.3 Avaliação prequencial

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

#### 2.1.4 Métricas de ranking e nível de acaso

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

### 2.2 Aprendizado federado

#### 2.2.1 O paradigma federado

Em aprendizado federado, o conjunto de dados permanece distribuído entre os participantes do processo. Em vez de reunir as observações em um servidor central, cada cliente utiliza seus dados locais para atualizar uma cópia do modelo e envia ao servidor apenas os resultados dessa atualização [McMahan et al. 2017, Yang et al. 2019]. Dessa forma, o treinamento permite aproveitar o conhecimento produzido por múltiplas fontes sem centralizar diretamente as informações individuais.

Uma das estratégias fundamentais nesse paradigma é o FedAvg. Em uma rodada `t`, o servidor seleciona um conjunto de clientes e distribui o modelo global `w_t`. Cada cliente selecionado realiza uma ou mais etapas de treinamento local e obtém uma versão `w_t^k`; em seguida, o servidor agrega essas versões, normalmente por uma média ponderada pelo número de exemplos locais `n_k`:

```
w_{t+1} = Σ_k (n_k / n) · w_{t+1}^k ,   n = Σ_k n_k              (9)
```

O modelo agregado é distribuído novamente aos participantes na rodada seguinte. Esse processo combina aprendizado local e consolidação global sem exigir que as interações sejam transferidas ao servidor.

A vantagem principal do aprendizado federado é reduzir a exposição dos dados locais, mas essa arquitetura não elimina todos os riscos de privacidade: atualizações de parâmetros podem conter informações inferíveis sobre os exemplos usados no treinamento e, portanto, ainda podem exigir mecanismos adicionais de proteção [Kairouz et al. 2021]. Além disso, o desempenho depende de fatores como frequência de participação, heterogeneidade dos clientes, disponibilidade de dados e capacidade de comunicação.

No contexto de sistemas de recomendação, os conjuntos locais são frequentemente pequenos, esparsos e não independentes nem identicamente distribuídos (non-IID). Cada usuário ou dispositivo observa apenas uma parcela do catálogo e apresenta preferências que podem diferir significativamente das demais [Yang et al. 2019, Silva et al. 2023]. Nessas condições, modelos locais podem representar melhor usuários individuais, ao passo que modelos totalmente globais tendem a capturar padrões comuns a todo o grupo. O principal desafio é conciliar esses dois níveis de representação sem compartilhar diretamente os dados privados.

#### 2.2.2 Agregação em filtragem colaborativa federada

Em uma arquitetura federada, os vetores de usuário podem permanecer nos respectivos dispositivos, enquanto os vetores de itens são compartilhados e agregados pelo servidor [Ammad-ud-din et al. 2019, Chai et al. 2021]. Essa separação reduz a transferência de informações diretamente identificáveis e permite que a preferência individual seja representada por parâmetros que não saem do cliente.

Cada cliente recebe uma cópia dos vetores de itens necessários à sua atividade local, usa essas informações para gerar recomendações e atualiza os vetores de usuário e de itens a partir das interações observadas. A contribuição enviada ao servidor pode corresponder apenas aos vetores ou às diferenças de vetores modificados por aquele cliente, em vez de todo o catálogo. O servidor agrega as contribuições disponíveis e publica uma representação global atualizada dos itens [Yi et al. 2021, Zhang et al. 2023].

A agregação pode ser feita por média simples, média ponderada ou por outra regra definida pelo protocolo. Em todos os casos, cada vetor compartilhado representa o consenso das contribuições associadas ao respectivo item. Quando apenas uma parte dos itens é modificada em uma atualização, a agregação é esparsa: os parâmetros não envolvidos permanecem inalterados. Essa estrutura é especialmente relevante em catálogos grandes, nos quais transmitir e processar o modelo completo em cada comunicação seria computacionalmente caro [Sayapin et al. 2024].

As atualizações agregadas também apresentam heterogeneidade. Itens populares podem receber contribuições de muitos usuários em um mesmo intervalo, enquanto itens pouco observados podem receber apenas uma contribuição ou nenhuma. Essa diferença influencia tanto a estimativa dos vetores quanto a sensibilidade das agregações, pois a quantidade de informações combinadas varia conforme o item.

#### 2.2.3 Personalização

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

### 2.3 Privacidade diferencial

#### 2.3.1 Definição formal

Privacidade diferencial é uma propriedade de mecanismos aleatórios aplicados a conjuntos de dados. Um mecanismo `M` satisfaz `(ε, δ)`-privacidade diferencial se, para quaisquer dois conjuntos vizinhos `D` e `D'` e qualquer evento `S` no contradomínio de `M`,

```
Pr[M(D) ∈ S] ≤ e^ε · Pr[M(D') ∈ S] + δ                           (12)
```

O parâmetro `ε` limita a possibilidade de distinguir os resultados produzidos a partir de conjuntos vizinhos: quanto menor seu valor, maior é a semelhança exigida entre as distribuições. O parâmetro `δ` indica a probabilidade de o limite associado a `ε` não ser cumprido. Quando `δ = 0`, a garantia é chamada de privacidade diferencial pura; quando `δ > 0`, trata-se de privacidade diferencial aproximada [Dwork and Roth 2014].

A definição de conjuntos vizinhos determina a unidade protegida pelo mecanismo. No nível de registro, `D` e `D'` diferem por uma única interação. No nível de usuário, diferem pelo conjunto completo de interações associado a uma pessoa. No nível de item, diferem pelas interações relacionadas a um único item. Em sistemas de recomendação, o dado sensível é o histórico de interações do usuário; por isso, a proteção no nível de usuário é mais adequada do ponto de vista conceitual, embora seja mais restritiva do que a proteção no nível de registro [Friedman et al. 2015].

#### 2.3.2 Sensibilidade e mecanismo gaussiano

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

#### 2.3.3 Clipping

Em muitos processos de agregação, a magnitude das contribuições individuais não é conhecida. Para garantir uma sensibilidade finita, uma prática comum é limitar a norma de cada contribuição por meio do *clipping*:

```
clip(x, C) = x · min(1, C / ‖x‖)                                 (15)
```

Quando todas as contribuições têm norma limitada por `C`, a soma agregada tem sensibilidade limitada por `C`. Esse limite permite calibrar o ruído independentemente das magnitudes reais das atualizações.

A escolha de `C` representa um compromisso entre precisão e privacidade. Um limite muito pequeno reduz contribuições informativas e pode introduzir viés no modelo. Um limite muito grande conserva mais informação, mas exige maior ruído para manter o mesmo orçamento de privacidade. Na prática, `C` pode ser definido a partir do domínio, de quantis das normas observadas ou de uma análise que não exponha informações sensíveis [Zhang et al. 2022].

#### 2.3.4 Composição e contabilidade por RDP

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

#### 2.3.5 Privacidade local e central

O mecanismo de ruído pode ser aplicado em diferentes pontos da arquitetura. Na privacidade local, cada participante perturba sua própria contribuição antes de enviá-la ao servidor. Nesse modelo, o agregador não precisa ser considerado confiável em relação às mensagens individuais.

Na privacidade central, o agregador recebe as contribuições sem ruído local e aplica uma perturbação ao resultado consolidado. Esse modelo exige confiança no agregador, mas permite que o ruído seja aplicado uma única vez à soma ou à média, em vez de ser acumulado em todas as mensagens.

| | Ruído aplicado | Confiança exigida | Diluição pela agregação |
|---|---|---|---|
| Local | por contribuição, no cliente | nenhuma em relação ao agregador | não há |
| Central | no resultado agregado | agregador confiável | pode haver diluição pela soma |

Quando `k` contribuições independentes são perturbadas localmente, o ruído agregado tende a aumentar com `√k`. A perturbação central pode ser calibrada diretamente para a sensibilidade da agregação e não acumula o ruído de cada participante separadamente. A diferença entre os modelos não envolve apenas a quantidade de ruído: também determina quais informações são visíveis ao servidor e em qual agente é depositada a confiança.

#### 2.3.6 Pós-processamento e o divisor público

A privacidade diferencial é preservada sob pós-processamento. Se `M` garante `(ε, δ)`-DP e `g` é uma transformação que não utiliza os dados originais, então `g(M(D))` também garante a mesma privacidade [Dwork and Roth 2014]. Essa propriedade permite aplicar operações como ordenação, arredondamento ou escala sem consumir novo orçamento.

Publicar a soma das contribuições limitadas,

```
S(D) = Σ_i clip(δ_i, C)                                          (19)
```

é uma consulta com sensibilidade limitada por `C`. Dividir essa soma por uma constante pública `B` também é uma operação de pós-processamento, pois `B` é conhecido antes da consulta e não depende dos dados. Nesse caso, a sensibilidade passa a ser `C/B`.

Em contrapartida, dividir pelo número de contribuintes ou pela soma de pesos obtida a partir do conjunto de dados transforma o divisor em uma estatística adicional do próprio conjunto. Essa operação não pode ser considerada pós-processamento, porque a função aplicada passa a depender dos dados protegidos. A calibração do ruído baseada em `C/B` deixa de ser válida, ainda que o numerador tenha sido perturbado.

Essa restrição exige que o divisor seja definido independentemente dos dados ou que o próprio divisor seja tratado como uma consulta privada. A primeira opção permite uma garantia formal simples, mas pode mudar a escala da média quando o número real de contribuições difere do esperado. A segunda opção exige contabilizar o custo de privacidade da divulgação ou utilização desse divisor.

Em aprendizado federado, esse problema também ocorre em agregações ponderadas. Quando os pesos dependem da quantidade de exemplos ou da frequência de participação de cada usuário, o fator de normalização pode carregar informação específica do conjunto de dados. Para garantir privacidade diferencial, o protocolo precisa fixar esses pesos por uma regra pública ou aplicar ruído e contabilidade às estatísticas utilizadas na normalização.

#### 2.3.7 Alcance da garantia

Em uma garantia no nível de usuário, a privacidade diferencial limita o que pode ser inferido sobre a participação do conjunto de interações dessa pessoa no processo publicado. Ela não significa, necessariamente, que todos os metadados associados à interação estejam protegidos.

Se o agregador recebe diretamente a identidade do participante e o identificador do item atualizado, esse padrão de participação pode ser observado mesmo que os vetores tenham sido perturbados. Da mesma forma, o mecanismo pode não proteger informações divulgadas por fontes externas ao processo formal de privacidade.

Técnicas como agregação segura podem impedir que o servidor observe contribuições individuais e permitir que ele receba apenas o resultado agregado [Bonawitz et al. 2017, Chen et al. 2022]. Nesse sentido, agregação segura e privacidade diferencial são complementares: a primeira protege o conteúdo durante a coleta, enquanto a segunda limita o que pode ser inferido a partir do resultado publicado.

Por isso, uma afirmação de privacidade deve especificar a unidade protegida, o modelo de confiança, as informações visíveis ao agregador e as liberações consideradas pela composição. Nenhum mecanismo isolado protege simultaneamente todos esses aspectos sem considerar o protocolo completo em que é aplicado.

---

### 2.4 Contabilidade do orçamento de privacidade

A contabilidade de privacidade soma os efeitos das liberações realizadas ao longo de um processo. Em sistemas que compartilham atualizações por grupos ou períodos, uma mesma unidade protegida pode participar de várias liberações. Seja `T` o número de liberações nas quais essa unidade aparece. Com `δ` fixo e `T` liberações gaussianas de razão ruído/sensibilidade `σ`, a expressão (18) assume a forma

```
ε = min_α [ T·α/(2σ²) + ln(1/δ)/(α−1) ]                          (20)
```

Essa relação mostra que o orçamento final depende do número de liberações e da razão entre ruído e sensibilidade. Mesmo que o mecanismo aplicado em cada etapa seja idêntico, a composição pode produzir um `ε` crescente à medida que `T` aumenta. Por isso, a contabilidade deve considerar não apenas o parâmetro do mecanismo, mas também a frequência e o padrão de participação da unidade protegida.

Se unidades diferentes participam de quantidades distintas de liberações, o orçamento pode variar entre elas. Nesse caso, uma análise agregada pode ocultar participantes com maior exposição. Uma descrição adequada da garantia deve indicar a unidade utilizada na contabilidade, o número máximo ou a distribuição de liberações consideradas e a ordem `α` utilizada na conversão de RDP para `(ε, δ)`-DP.

---

## 3. Trabalhos Relacionados

Esta seção discute três trabalhos que servem de referência direta para as áreas apresentadas na seção 2: recomendação incremental em fluxo, aprendizado federado em dispositivos e privacidade em recomendação federada. Para cada um, descreve-se o problema tratado, a proposta dos autores e a diferença em relação a este trabalho.

### 3.1 Recomendação incremental em fluxo

Vinagre, Jorge e Gama (2014) tratam da recomendação com feedback positivo em fluxo de dados. O problema é que os modelos de fatoração de matrizes tradicionais assumem um conjunto fixo de dados e precisam ser retreinados quando novas interações chegam, o que se torna inviável em fluxos contínuos [Vinagre et al. 2014].

Os autores propõem o ISGD (*Incremental Stochastic Gradient Descent*), que atualiza os vetores de usuário e de item com um único passo de gradiente por interação observada. O modelo não armazena o histórico nem retreina sobre ele: cada evento é usado uma vez e descartado. A avaliação é feita de forma prequencial, com o modelo medido antes de incorporar cada evento.

Este trabalho usa a mesma regra de atualização como ponto de partida e o ISGD como baseline centralizado. A diferença está no escopo: aqui o treinamento é distribuído entre clientes, as atualizações de item são agregadas por um servidor e o objeto de estudo é o efeito de mecanismos de privacidade sobre esse processo. O ISGD não trata de federação nem de privacidade.

### 3.2 Aprendizado federado em dispositivos

Sayapin et al. (2024) estudam a predição do próximo aplicativo em dispositivos móveis. O problema combina dados sequenciais, distribuídos entre dispositivos e sensíveis; o servidor é tratado como não confiável.

Os autores propõem o SeqMF (*Sequential Matrix Factorization*) e um esquema de treinamento federado. Os vetores associados aos usuários podem ser atualizados localmente, enquanto os vetores associados aos itens são compartilhados por meio do processo colaborativo. Para proteger o que é transmitido, propõem o QHarmony, um mecanismo de privacidade diferencial local [Sayapin et al. 2024].

Este trabalho compartilha a separação entre parâmetros locais e globais, mas difere em três pontos. O alvo é a recomendação top-K de itens, e não a predição sequencial do próximo aplicativo. O protocolo é orientado a um fluxo contínuo, com agregação por item e cópias locais persistentes, em vez de ciclos com uma matriz global. E a privacidade é tratada de forma comparativa: são avaliadas as variantes local e central com contabilidade RDP, em vez de um único mecanismo local.

### 3.3 Privacidade em recomendação federada

Minto et al. (2021) tratam da privacidade das atualizações em filtragem colaborativa federada com feedback implícito. O ponto de partida é que as atualizações transmitidas pelos clientes podem revelar informações sobre as interações que as originaram.

Os autores propõem uma filtragem colaborativa federada com privacidade diferencial local no nível de usuário. Além de perturbar os gradientes enviados pelos clientes, introduzem uma rede proxy que remove metadados e embaralha os relatórios antes de encaminhá-los ao servidor. Dessa forma, a recomendação busca reduzir tanto a informação revelada pelas atualizações quanto a possibilidade de vincular mensagens consecutivas ao mesmo usuário. O compromisso entre proteção e qualidade das recomendações é avaliado em conjuntos de dados de interação implícita [Minto et al. 2021].

Diferentemente, este trabalho não propõe um novo mecanismo. Parte do mecanismo gaussiano com contabilidade RDP e investiga um aspecto anterior ao ruído: a própria normalização da agregação. Como discutido na seção 2.3.6, um divisor dependente dos dados invalida a calibração do ruído, e o custo de substituí-lo por um divisor público é medido neste trabalho.


---

## 4. Materiais e Métodos

Esta seção descreve os dados, o modelo, o protocolo de avaliação, a implementação e o delineamento dos experimentos.

### 4.1 Dados

O estudo utiliza o conjunto de dados MovieLens 32M, composto por avaliações explícitas de usuários sobre filmes em uma escala de 0,5 a 5 [Harper and Konstan 2015]. Como o modelo considerado neste trabalho utiliza feedback positivo, foram mantidas apenas as avaliações com nota igual a 5. Cada avaliação selecionada foi convertida em uma interação binária, independentemente da frequência anterior ou da força da preferência do usuário, conforme o tratamento adotado em recomendação com feedback positivo [Vinagre et al. 2014].

As interações foram ordenadas pelo `timestamp` antes da divisão dos dados, preservando a sequência temporal entre os eventos. Foram considerados dois particionamentos. No primeiro, 10% das interações formam o conjunto de treino inicial, 10% são reservadas para validação e 80% constituem o fluxo incremental de teste. No segundo, 20% das interações formam o treino inicial e 80% são utilizadas no fluxo incremental. Em ambos os casos, a etapa incremental processa apenas eventos posteriores aos usados no treinamento inicial.

### 4.2 ISGD

O modelo representa usuários e itens por vetores latentes e estima a afinidade entre eles por meio do produto interno descrito na seção 2.1.2. Os parâmetros são ajustados por descida de gradiente estocástica. Antes da fase incremental, é realizado um treinamento em lote sobre o conjunto inicial para obter uma representação global dos usuários e dos itens.

O ISGD (*Incremental Stochastic Gradient Descent*) mantém esse modelo em um único estado global e corresponde à fatoração incremental proposta por Vinagre, Jorge e Gama [Vinagre et al. 2014]. Para cada interação `(u, i)`, o vetor do usuário `p_u` e o vetor do item `q_i` são atualizados pelas equações (3) e (4). Não há comunicação entre participantes ou agregação de parâmetros: todas as interações são processadas sequencialmente pelo mesmo modelo.

Nesta versão, o vetor de usuário é reutilizado em eventos posteriores e o vetor de item é atualizado no lugar. O ISGD representa o baseline centralizado incremental do trabalho e permite avaliar os efeitos da distribuição federada e da agregação em relação a um processo que aprende diretamente com todas as interações.

### 4.3 FISGD

O FISGD (*Federated Incremental Stochastic Gradient Descent*) distribui o treinamento entre clientes associados aos usuários. Cada cliente mantém seu vetor latente `p_u` e cópias locais dos vetores dos itens com os quais já interagiu. Para cada interação, o cliente atualiza o vetor do usuário e a cópia local do item observado.

As alterações locais não são enviadas ao servidor imediatamente. As contribuições são acumuladas até um intervalo de agregação definido pelo protocolo. Nesse momento, o servidor recebe a diferença entre o estado local de cada vetor e sua referência no estado global anterior. Os deltas associados ao mesmo item são agregados e utilizados para atualizar a matriz global. Em seguida, as referências locais são sincronizadas com a versão global vigente.

O FISGD conserva o vetor de usuário no cliente e compartilha apenas atualizações relacionadas aos vetores de itens. Dessa forma, a atualização incremental realizada em um cliente pode contribuir para o modelo global sem exigir a transmissão de toda a matriz de itens a cada interação.

#### 4.3.1 Funcionamento do fluxo federado

O fluxo processado pelo FISGD é composto pelas seguintes etapas:

1. O modelo global é inicializado a partir do treinamento em lote sobre o conjunto inicial;
2. cada cliente recebe uma representação inicial dos itens disponíveis;
3. ao observar uma interação, o cliente gera o vetor atualizado do usuário e a cópia atualizada do vetor do item observado;
4. os vetores de usuário permanecem locais;
5. as alterações nos vetores de itens são acumuladas até o limite da agregação;
6. o servidor agrupa os deltas por item e publica a matriz global atualizada;
7. os clientes sincronizam as referências usadas no cálculo dos próximos deltas;
8. o processo é repetido até o término do fluxo.

Esse protocolo separa o estado pessoal do usuário do estado compartilhado dos itens. A sincronização não exige a transferência dos vetores completos em todas as etapas, pois cada contribuição representa apenas a alteração produzida localmente desde a agregação anterior.

O intervalo entre sincronizações também afeta o grau de atualização do modelo global. Intervalos menores permitem incorporar alterações com maior frequência, enquanto intervalos maiores reduzem o número de agregações e podem aumentar o acúmulo de contribuições locais.

#### 4.3.2 Agregação das contribuições

Ao atingir o intervalo de agregação, o cliente disponibiliza ao servidor as alterações produzidas nos vetores dos itens que modificou. Cada contribuição é representada pelo delta

```
δ_u,i = q_local(u, i) − q_base(u, i)
```

em que `q_local(u, i)` é o vetor local após as interações do usuário e `q_base(u, i)` é o vetor utilizado como referência antes das atualizações locais. Assim, cada comunicação corresponde ao trabalho realizado pelo cliente desde a agregação anterior, e não à transmissão do vetor completo do item.

O servidor agrupa os deltas associados ao mesmo item. Quando a agregação é ponderada pela atividade do usuário, o vetor global atualizado pode ser calculado por

```
q_i ← q_i + Σ_u n_u · δ_u,i / Σ_u n_u
```

em que `n_u` representa a quantidade de interações do usuário no intervalo. Essa operação permite que usuários com mais contribuições tenham maior influência no vetor agregado. Alternativamente, uma média simples pode atribuir o mesmo peso a todos os deltas recebidos.

Após a agregação, o vetor global representa o consenso das contribuições disponíveis para o item. Os clientes atualizam suas referências locais para a versão recém-agregada. Os próximos deltas, portanto, medem apenas as novas alterações produzidas após essa sincronização.

### 4.4 Protocolo de avaliação

A avaliação segue o protocolo prequencial *test-then-train*. Para cada interação `(u_t, i_t)`, o modelo utiliza seu estado anterior ao evento para gerar o ranking dos itens disponíveis. A posição do item observado é utilizada para calcular as métricas antes que o mesmo evento atualize o modelo.

Antes da avaliação, os itens já observados pelo usuário são removidos do ranking. Essa filtragem evita que a métrica recompense recomendações de itens previamente consumidos. As medidas principais são HR@20 e NDCG@20, descritas na seção 2.1.4.

Os resultados são comparados com o acaso calculado em cada instante do fluxo e com um ranker de popularidade baseado nas interações anteriores. A referência aleatória considera o catálogo disponível no momento da avaliação, em vez de utilizar somente o tamanho final da janela.

No FISGD, o intervalo de agregação determina quantos eventos são processados entre duas sincronizações. A relação entre tamanho da janela e intervalo define o número de rodadas e, consequentemente, a frequência com que o estado global é atualizado.

### 4.5 Delineamento experimental

O trabalho foi organizado em quatro etapas. Na primeira, o código foi corrigido e validado por meio de comparações controladas. Na segunda, os hiperparâmetros do modelo e do processo federado foram ajustados na janela de validação, sem utilizar os dados reservados para teste. Na terceira etapa, as configurações selecionadas foram avaliadas em fluxos independentes para verificar o comportamento em janelas maiores e em um particionamento com maior proporção de treino. Por fim, a camada de privacidade foi aplicada às variantes estudadas.

Na fase de privacidade, as contribuições são limitadas por clipping antes da agregação e perturbadas por ruído gaussiano. O orçamento de privacidade é contabilizado por RDP com `δ = 10⁻⁵`, conforme a seção 2.4. Para cada configuração são considerados o desempenho das métricas de ranking e o valor de `ε` correspondente, permitindo comparar utilidade e privacidade.

---

## 5. Experimentos e Resultados

Esta seção apresenta os experimentos e os resultados. Salvo indicação contrária, todos usam as variantes descritas nas subseções 4.2 e 4.3.

### 5.1 Dados e janelas de avaliação

| Janela | Eventos | Usuários | Catálogo final | Usuários frios | Baseline aleatório |
|---|---|---|---|---|---|
| Validação (10-10-80) | 459.657 | 14.628 | 3.223 | 98% | 0,007630 |
| Teste (10-10-80) | 3.677.261 | 146.787 | 35.049 | 99,9% | 0,002256 |
| Teste (20-80) | 3.677.261 | 146.787 | 35.049 | 99,9% | 0,002256 |

O catálogo cresce cerca de 11 vezes da validação para a janela de teste, e a proporção de usuários frios passa de 98% para 99,9%. Esse é o fator que domina a comparação entre os regimes: o mesmo modelo enfrenta uma tarefa muito mais difícil no teste. A média analítica do acaso ao longo da validação, calculada evento a evento por `K/|C_t|`, é 0,0091, e é essa a referência usada na análise de privacidade.

### 5.2 Correção e validação do código

A primeira versão do FISGD produzia HR@20 de aproximadamente 0,005 na janela de 3,67M, valor próximo do aleatório. A falha era silenciosa: não havia erro nem NaN nos logs. O diagnóstico mostrou que o HR era insensível à frequência de agregação — 0,00515 com uma rodada, 0,00535 com 5.000, 0,00534 com 17.000 e 0,00535 com 136.000 —, o que indicava que o modelo estava quebrado independentemente da agregação.

Um teste A/B isolou a causa. Com `lr = 0,55` e `iter = 10`, ocorria overflow numérico em streams longos; sem guardas, o overflow virava NaN e contaminava o vetor global. A agregação antiga escrevia o vetor global em todos os clientes que possuíam o item, espalhando o NaN para 94,9% dos pares locais. Com as guardas numéricas, o HR subiu de 0,006575 para 0,00759 no teste controlado, e o número de pares não-finitos caiu de 189.748 para zero.

As correções incluíram: rejeição de vetores não-finitos e limite de norma em `safe_vector`; remoção do broadcast do vetor global para as cópias locais; descarte de deltas inválidos na agregação; e a máscara `seen_history`, que remove do ranking os itens vistos no treino. Duas otimizações — refresh incremental da agregação e avaliação com `argpartition` — foram validadas bit a bit: HR@20 = 0,0625858 e NDCG@20 = 0,0248906, com os mesmos 28.768 acertos em 459.657 eventos. A validação ficou 2,5 vezes mais rápida (207 s contra 524 s).

### 5.3 Busca de hiperparâmetros

A busca cobriu 121 configurações de FISGD em seis estágios, todas avaliadas na mesma janela de validação e com a mesma semente. Todas terminaram sem falha e sem valores não-finitos. O ótimo é interior: `d = 200`, `reg = 0,40`, `lr = 0,12`, `iter = 8` e `b_iter = 1`.

| Configuração | HR@20 | NDCG@20 | Custo na validação |
|---|---|---|---|
| `agg = 64.000` (máximo bruto) | 0,062812 | 0,025004 | ~1.295 s |
| `agg = 24.000` (recomendada) | 0,062586 | 0,024891 | ~670 s |

A configuração recomendada é a de 24.000 rodadas: a diferença para o máximo é de cerca de 0,6 erro padrão e o custo é a metade. O baseline ISGD, ajustado com o mesmo protocolo de máscara, obteve HR@20 = 0,057504 e NDCG@20 = 0,023105. Na validação, o FISGD supera o ISGD em 8,83% de HR e 7,73% de NDCG.

Como a seleção foi feita sobre uma única validação, o número a reportar tem viés otimista. O valor honesto é aproximadamente 0,062 ± 0,001, e não o máximo bruto.

### 5.4 Avaliação out-of-sample

Antes da avaliação no teste, foi necessário corrigir um artefato de parametrização. O parâmetro `aggregations` é o número de rodadas, e não o intervalo: o intervalo efetivo é `n / aggregations`. Usar 24.000 rodadas na validação corresponde a 20 eventos por rodada; na janela de teste, o mesmo valor corresponde a 154 eventos. Para preservar o comportamento, o valor correto no teste é 183.864.

| Execução | HR@20 | NDCG@20 | Tempo |
|---|---|---|---|
| ISGD | **0,052007** | **0,023057** | 3.706 s |
| FISGD (intervalo 20) | 0,048867 | 0,021026 | 3.754 s |
| FISGD (intervalo 154) | 0,045276 | 0,019131 | 9.033 s |
| Aleatório | 0,002256 | — | — |

A correção do intervalo recuperou 7,9% de HR. Mesmo corrigido, o FISGD fica 6,0% abaixo do ISGD em HR e 8,8% em NDCG. O controle com o particionamento 20-80, que dobra o treino em lote, confirma o padrão: ISGD 0,052199 e FISGD 0,048810, com variação de −0,1% para o FISGD em relação ao split anterior.

| Regime | Catálogo | FISGD | ISGD | Vencedor |
|---|---|---|---|---|
| Validação 10-10-80 (459k) | 3,2k | **0,062586** | 0,057504 | FISGD +8,8% |
| Teste 10-10-80 (3,67M) | 35k | 0,048867 | **0,052007** | ISGD +6,0% |
| 20-80 (3,67M) | 35k | 0,048810 | **0,052199** | ISGD +6,5% |

A vantagem do FISGD é, portanto, dependente de regime: aparece com catálogo pequeno e se inverte com catálogo grande. O ISGD é mais robusto à mudança de regime.

### 5.5 Fase de privacidade

#### 5.5.1 Calibração

A calibração mediu a distribuição das contribuições antes de escolher o limiar de clipping. A norma do delta tem média 0,0941, p50 0,0467, p95 0,3948 e máximo 0,6626. O grupo de agregação tem tamanho médio 1,016, com p90 igual a 1 e máximo 20. A soma dos pesos de atividade, que é o divisor da média ponderada, tem média 7,887, p50 7 e máximo 20.

Duas consequências orientaram o desenho. Primeiro, o `C = 0,40` usado inicialmente nunca clipava, porque excede o maior delta observado. Segundo, com grupo de tamanho próximo de 1, a privacidade central não tem vantagem de diluição sobre a local nesse intervalo.

#### 5.5.2 Primeira varredura

A primeira varredura usou `C = 0,40` e mediu 18 configurações. O clipping sozinho reduziu o HR de 0,0625 para 0,0508, uma perda de 19% atribuída ao limiar e não ao ruído. A curva de HR não foi monotônica: caiu até um mínimo em σ = 0,05 e voltou a subir em σ = 0,5. O diagnóstico mostrou que o efeito vem da norma dos vetores: o ruído derruba o cosseno com o vetor treinado, mas infla a norma, e a componente útil `cos × norma` volta a crescer.

A medição também corrigiu a referência de acaso. O valor usado inicialmente, 0,0076, subestimava o acaso ao longo do fluxo; a média correta é 0,0091. Com ela, o ponto em σ = 0,05 está praticamente no acaso.

#### 5.5.3 Duas hipóteses de ameaça

Como a normalização do FISGD depende dos dados, foram definidos dois modos de agregação.

| | Relaxado | Estrito |
|---|---|---|
| Agregação | média ponderada pela atividade | soma por cliente |
| Divisor | `Σ n` observado, tratado como público | constante pública `B = 1` |
| Sensibilidade | `C / Σ n`, condicionada | `C` |
| `ε` | `α / (2σ²)` | `α / (2σ²)` |

O `ε` é idêntico nos dois para o mesmo σ, o que torna a comparação honesta: mesmo orçamento, hipóteses diferentes. O limiar foi calibrado no p95 das contribuições de cada modo: `C = 2,50` no relaxado e `C = 4,38` no estrito.

#### 5.5.4 Fronteiras na validação

| Etapa | Relaxado | Estrito |
|---|---|---|
| sem DP | 0,062549 (100%) | 0,062549 (100%) |
| normalização DP-válida | 0,062549 (100%) | **0,029679 (47,5%)** |
| + clipping calibrado | 0,061063 (97,6%) | 0,032128 (51,4%) |
| + ruído σ = 0,01 | 0,011102 (17,7%) | 0,033582 (53,7%) |
| + ruído σ = 0,05 | 0,008928 (14,3%) | 0,023722 (37,9%) |
| + ruído σ = 0,5 | 0,011931 (19,1%) | 0,009122 (14,6%) |
| acaso | 0,0091 (14,5%) | 0,0091 (14,5%) |

Três leituras. O custo da validade formal é de −52,5% e ocorre antes de qualquer ruído, na troca do divisor. Com `C` calibrado, o clipping deixa de ser um custo relevante: custa 2,4% no relaxado e melhora o HR em 8,3% no estrito, onde regulariza um modelo que sem ele opera com passos grandes demais. E as duas fronteiras se cruzam: no mesmo σ, o estrito domina a faixa intermediária de `ε` (entre 10³ e 10⁶), enquanto o relaxado só vence quando o ruído é desprezível ou quando ambos já estão no acaso.

A robustez aparente do estrito tem uma ressalva. Como a agregação soma os deltas sem divisão, os itens com mais de uma contribuição recebem passos maiores e os vetores saturam no limite de norma. O modelo fica insensível a perturbações porque já opera longe do ótimo, e não porque o ruído seja inofensivo.

#### 5.5.5 Confirmação na janela 20-80

| Configuração | HR@20 | NDCG@20 | `ε` médio | `ε` máximo |
|---|---|---|---|---|
| relaxado, sem DP | 0,048810 | 0,020979 | ∞ | ∞ |
| estrito, sem DP | 0,049412 | 0,021179 | ∞ | ∞ |
| estrito, σ = 0,01 | 0,004238 | 0,001609 | 1,4 × 10⁵ | 3,0 × 10⁷ |
| estrito, σ = 0,05 | 0,013191 | 0,006975 | 5,6 × 10³ | 1,2 × 10⁶ |

O custo da normalização válida não se reproduziu nessa janela: os dois baselines são indistinguíveis (0,0494 contra 0,0488). A explicação provável é que, com 99,9% de usuários frios, o modelo é dominado pelos vetores aprendidos no treino em lote e a diferença na agregação incremental tem efeito pequeno. Nessa janela, portanto, o custo da privacidade vem do ruído, não da normalização.

O ruído continua não monotônico: σ = 0,05 supera σ = 0,01 por um fator de 3,1. O orçamento também é maior, porque o usuário mais pesado tem 5.525 liberações, o que eleva o `ε` máximo em uma ordem de grandeza. O melhor ponto com orçamento declarado é σ = 0,05, com 5,8 vezes o acaso, mas apenas 27% do baseline.

### 5.6 Discussão

Três resultados organizam a leitura do trabalho. O primeiro é a inversão de regime: o FISGD ganha na validação e perde no teste, e o que muda entre as janelas é o tamanho do catálogo e a proporção de usuários frios. A personalização local ajuda quando o catálogo é pequeno e há reaproveitamento entre usuários; com catálogo grande e quase todos os usuários novos, ela deixa de compensar.

O segundo é que o custo da privacidade depende do regime. Na validação, metade da perda vem da normalização exigida pela garantia; na janela 20-80, essa perda desaparece e sobra apenas o custo do ruído. Em nenhum dos dois regimes, porém, o ruído necessário para um `ε` pequeno preserva utilidade: abaixo de `ε = 10³`, as duas variantes estão no nível do acaso.

O terceiro é que o modelo tem margem pequena sobre a frequência. Na validação, um ranker de popularidade obtém HR@20 de 0,126, o dobro do FISGD sem ruído. Isso indica que boa parte do sinal aprendido é de popularidade, e ajuda a explicar por que perturbações pequenas nos vetores já alteram tanto o ranking.

---

## 6. Conclusões

### 6.1 Síntese

O trabalho corrigiu uma falha silenciosa na implementação do FISGD, ajustou seus hiperparâmetros e o comparou com o ISGD em três regimes. Na validação, o FISGD é superior em 8,8% de HR@20; nas duas janelas de teste, é inferior em cerca de 6%. A vantagem existe, mas não se sustenta quando o catálogo cresce e quase todos os usuários são novos.

Na fase de privacidade, o trabalho mostrou que o principal obstáculo não é o ruído, e sim a normalização. A agregação do FISGD divide as contribuições por um valor que depende dos dados, o que impede a calibração da sensibilidade; tornar a garantia válida exige um divisor público. Na validação, essa substituição custa 52,5% do HR antes de qualquer perturbação. Na janela 20-80, o custo não se repete, porque o modelo é dominado pelo treino em lote.

Em ambos os regimes, o orçamento de privacidade só se torna pequeno em níveis de ruído que destroem a utilidade. Para `ε ≤ 10³`, as variantes local e central ficam no acaso. A conclusão é que a privacidade diferencial formal, tal como implementada, não oferece um ponto de operação útil nesta arquitetura.

### 6.2 Limitações

1. **Semente única.** A variância do ruído se confunde com a da inicialização. Os números são medições pontuais, sem barra de erro, e diferenças finas entre configurações vizinhas não devem ser tratadas como significativas.
2. **Viés de seleção.** As 121 configurações foram escolhidas em uma única validação, o que introduz viés otimista; o valor honesto é aproximadamente 0,062 ± 0,001.
3. **`aggregations` não é invariante** ao tamanho da janela. O intervalo efetivo deve ser sempre reportado.
4. **Filtro de nota 5.** O pré-processamento mantém apenas avaliações com nota 5, 4,6 milhões das 32 milhões originais. Usuários e itens que só receberam notas menores desaparecem, e o cenário deixa de tratar qualquer interação como positiva.
5. **`ε` elevado.** Para o usuário mais pesado do teste, `ε ≈ 1` exigiria σ próxima de 400. A fronteira é o resultado, não um ponto de operação.
6. **A garantia cobre o conteúdo, não a participação.** Sem agregação segura, o servidor aprende quais itens cada usuário tocou.
7. **Divergência entre clientes.** Como as cópias locais não são resetadas a cada rodada, os clientes podem se afastar do modelo global. O trabalho não aplica regularização entre as visões local e global.
8. **Custo computacional.** O FISGD é cerca de 36% mais caro que o ISGD na janela de 80% (5.367 s contra 3.941 s).

### 6.3 Trabalhos futuros

O eixo do intervalo de agregação (20, 200 e 2.000 eventos) é o próximo passo natural: é o único cenário em que a privacidade central pode diluir ruído e superar a local. Também caberia implementar a variante em que o cliente não envia o identificador de usuário ao servidor, aproximando o protocolo da premissa de anonimato. Por fim, a avaliação por faixas de popularidade permitiria medir o viés introduzido pela ponderação por atividade e pela agregação por item.

---

## Apêndice A — Arquivos e artefatos

### Código

| Arquivo | Papel |
|---|---|
| `fisgd.py` | FISGD não otimizado |
| `fisgd_optimized.py` | FISGD de produção (grid e holdouts) |
| `fisgd_grid_opt.py` | driver do grid de FISGD |
| `isgd.py` | ISGD |
| `isgd_grid.py` | grid de ISGD (com `MASK_TRAIN_HISTORY`) |
| `params.py` | proporções 0,1 / 0,1 / 0,8 |
| `fisgd_dp.py` | FISGD com camada de privacidade (local / central) |
| `dp_sweep.py` | driver do sweep de privacidade, resumível |
| `dp_diag.py` | diagnóstico de norma, cosseno e segmentos por σ |
| `dp_plot.py`, `dp_compare.py` | consolidação dos CSVs e gráficos |
| `dp_calib.py` | calibração do clipping por modo |

### Resultados

| Arquivo | Conteúdo |
|---|---|
| `logs/fisgd_grid/grid_results_opt_10-10-80.csv` | 121 configurações de FISGD |
| `logs/isgd_grid/grid_results_masked.csv` | baseline ISGD mascarado |
| `logs/fisgd_dp/dp_results_10-10-80_validation_by_mode.csv` | 36 execuções da fase de privacidade |
| `logs/fisgd_dp/dp_results_20-80-0_validation_strict_wC.csv` | confirmação no 20-80 |
| `graficos/` | curvas de médias móveis, fronteiras e diagnósticos |

---

## Apêndice B — Comandos de reprodução

```powershell
# Grid de FISGD (6 estágios)
python C:\Users\Matt\AppData\Local\Temp\opencode\run_fisgd_grid_10_10_80.py

# Avaliação out-of-sample no teste completo
python C:\Users\Matt\AppData\Local\Temp\opencode\holdout_eval.py `
  --model fisgd --stream test --aggregations 183864 --tag fisgd-holdout

# Split 20-80
python C:\Users\Matt\AppData\Local\Temp\opencode\run_20_80_0.py --model fisgd --aggregation-interval 20

# Fase de privacidade: calibração, sweeps e consolidação
python dp_calib.py --limit 200000
python dp_sweep.py --mode relaxed --clip 2.50 --ids 0,1,2,3,4,5,6,7,8 --out-suffix _relaxed_wA
python dp_sweep.py --mode strict  --clip 4.38 --ids 0,1,2,3,4,5,6,7,8 --out-suffix _strict_wA
python dp_compare.py --cache 10-10-80 --stream validation

# Confirmação no 20-80
python dp_sweep.py --cache 20-80-0 --stream validation --mode strict --clip 4.38 --ids 0,13,15 --out-suffix _strict_wC
```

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

HARPER, F. M.; KONSTAN, J. A. The MovieLens datasets: history and context. **ACM Transactions on Interactive Intelligent Systems**, v. 5, n. 4, artigo 19, 2015.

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
