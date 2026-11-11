# Federated Stream Based Recommender System (trying to be at least)

## ISGD (Incremental SGD from Vinagre et al.)

## FISGD (Federated Incremental SGD)

1. O servidor inicializa o modelo global usando batch
    - O modelo precisa existir antes dos usuários começarem a interagir com o sistema.
    - Possível justificativa: o Vinagre comenta sobre usar batch antes de incremental para evitar cold-start, basicamente estamos fazendo isso aqui também, mas até que ponto isso interfere na questão de privacidade é algo a se discutir.
2. Cada cliente é inicializado com um vetor de usuário local e uma cópia dos vetores globais atuais dos itens.
    - Ou seja, cada cliente recebe o modelo global no estado atual.
3. O fluxo incremental é processado uma interação por vez.
4. Antes de cada atualização local, o cliente classifica os itens disponíveis e registra se o item observado aparece nas recomendações do top-k
    - Usa o modelo global como fallback para os itens que ainda não foram observados pelo cliente.
    - Seria uma maneira de simular que esse item existe no catálogo e existe no sistema do cliente, mas o cliente ainda não interagiu com ele.
5. O cliente atualiza seu vetor de usuário e o vetor local do item observado.
6. Os vetores atualizados dos itens são coletados até o próximo limite de
   agregação.
7. O servidor agrega os vetores locais dos itens usando o FedAvg ponderado.
8. O modelo global completo e atualizado dos itens é copiado para todos os
   clientes existentes.
   - Aqui finaliza o fluxo federado que começa no passo 2.
9. O processo se repete até o fim do fluxo, e a taxa final de acerto (Hit Rate@k)
   é registrada.

