import pandas as pd
import pickle
from sklearn.preprocessing import MinMaxScaler
import tkinter as tk
from tkinter import ttk, messagebox
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

class PredictorApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistema de Previsão de Desconto - Random Forest")
        self.root.geometry("1400x900")
        self.root.configure(bg='#ecf0f1')
        
        # Carregar modelo
        try:
            with open('modelo_randomforest.pkl', 'rb') as f:
                self.modelo = pickle.load(f)
            with open('scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao carregar modelo: {str(e)}")
            root.destroy()
            return
        
        # Criar interface
        self.criar_interface()
    
    def criar_interface(self):
        # Container principal
        container = tk.Frame(self.root, bg='#ecf0f1')
        container.pack(fill='both', expand=True, padx=10, pady=10)
        
        # Dividir em duas colunas: esquerda (inputs) e direita (outputs)
        frame_esquerda = tk.Frame(container, bg='#ecf0f1')
        frame_esquerda.pack(side='left', fill='both', expand=True, padx=(0, 5))
        
        frame_direita = tk.Frame(container, bg='#ecf0f1')
        frame_direita.pack(side='right', fill='both', expand=True, padx=(5, 0))
        
        # ==================== LADO ESQUERDO: INPUTS ====================
        
        # Título principal
        titulo = tk.Label(frame_esquerda, text="SISTEMA DE PREVISÃO DE DESCONTO", 
                         font=('Segoe UI', 20, 'bold'), bg='#ecf0f1', fg='#2c3e50')
        titulo.pack(pady=(0, 20))
        
        # ========== SEÇÃO 1: VARIÁVEIS DE ENTRADA ==========
        frame_entrada = tk.LabelFrame(frame_esquerda, text="  Dados do Cliente  ", 
                                     font=('Segoe UI', 13, 'bold'), bg='#ffffff', 
                                     fg='#34495e', padx=25, pady=20, relief='solid', bd=1)
        frame_entrada.pack(fill='both', expand=True, pady=(0, 15))
        
        self.campos_entrada = {}
        
        campos = [
            ('Região', 'id_regiao', '0-4'),
            ('Dólar (R$)', 'dolar', '4.0-6.0'),
            ('Faixa Faturamento Anual', 'faixa_faturamento_anual', '0-17'),
            ('Faixa Idade da Empresa', 'faixa_idade_empresa', '0-5'),
            ('Faixa Nº de Lojas', 'faixa_n_lojas', '0-11'),
            ('Faixa Nº de Funcionários', 'faixa_n_funcionarios', '0-13'),
            ('Faixa Capital Social', 'faixa_capital_social', '0-13'),
            ('Faixa Total de Produtos', 'faixa_total_produtos', '0-12')
        ]
        
        for i, (label, key, limite) in enumerate(campos):
            row = i // 2
            col = i % 2
            
            frame_campo = tk.Frame(frame_entrada, bg='#ffffff')
            frame_campo.grid(row=row, column=col, padx=15, pady=10, sticky='ew')
            
            lbl = tk.Label(frame_campo, text=f"{label}:", font=('Segoe UI', 10), 
                          bg='#ffffff', fg='#2c3e50', width=22, anchor='w')
            lbl.grid(row=0, column=0, sticky='w')
            
            entry = tk.Entry(frame_campo, font=('Segoe UI', 11), width=12, 
                           relief='solid', bd=1, highlightthickness=1, 
                           highlightbackground='#bdc3c7', highlightcolor='#3498db')
            entry.grid(row=0, column=1, padx=(5, 0))
            
            hint = tk.Label(frame_campo, text=f"({limite})", font=('Segoe UI', 8), 
                          bg='#ffffff', fg='#7f8c8d')
            hint.grid(row=0, column=2, padx=(5, 0))
            
            self.campos_entrada[key] = entry
        
        frame_entrada.columnconfigure(0, weight=1)
        frame_entrada.columnconfigure(1, weight=1)
        
        # ========== SEÇÃO 2: INFORMAÇÕES DO PRODUTO ==========
        frame_produto = tk.LabelFrame(frame_esquerda, text="  Informações do Produto e Negociação  ", 
                                     font=('Segoe UI', 13, 'bold'), bg='#ffffff', 
                                     fg='#34495e', padx=25, pady=20, relief='solid', bd=1)
        frame_produto.pack(fill='both', expand=True)
        
        self.campos_produto = {}
        
        campos_produto = [
            ('Preço de Lista (R$)', 'preco_lista'),
            ('Custos Totais + Impostos (R$)', 'custos_impostos'),
            ('Quantidade Desejada', 'quantidade'),
            ('Proposta Inicial - Vendedor (R$)', 'valor_inicial'),
            ('Contraproposta - Cliente (R$)', 'contraproposta')
        ]
        
        for i, (label, key) in enumerate(campos_produto):
            frame_campo = tk.Frame(frame_produto, bg='#ffffff')
            frame_campo.pack(fill='x', pady=8)
            
            lbl = tk.Label(frame_campo, text=f"{label}:", font=('Segoe UI', 10), 
                          bg='#ffffff', fg='#2c3e50', width=35, anchor='w')
            lbl.pack(side='left')
            
            entry = tk.Entry(frame_campo, font=('Segoe UI', 11), width=18,
                           relief='solid', bd=1, highlightthickness=1,
                           highlightbackground='#bdc3c7', highlightcolor='#3498db')
            entry.pack(side='left', padx=(10, 0))
            
            self.campos_produto[key] = entry
        
        # Botão Calcular - MAIOR e mais visível
        frame_botao = tk.Frame(frame_esquerda, bg='#ecf0f1')
        frame_botao.pack(pady=20)
        
        btn_calcular = tk.Button(frame_botao, text="🔍 CALCULAR RECOMENDAÇÃO", 
                                font=('Segoe UI', 14, 'bold'), bg='#27ae60', fg='white',
                                command=self.calcular, padx=40, pady=15, cursor='hand2',
                                relief='flat', activebackground='#229954', 
                                activeforeground='white', bd=0)
        btn_calcular.pack()
        
        # ==================== LADO DIREITO: OUTPUTS ====================
        
        titulo_resultado = tk.Label(frame_direita, text="RESULTADO DA ANÁLISE", 
                                   font=('Segoe UI', 20, 'bold'), bg='#ecf0f1', fg='#2c3e50')
        titulo_resultado.pack(pady=(0, 20))
        
        # ========== SEÇÃO 3: RECOMENDAÇÃO DO MODELO ==========
        self.frame_recomendacao = tk.LabelFrame(frame_direita, text="  Faixa de Desconto Recomendada  ", 
                                               font=('Segoe UI', 13, 'bold'), bg='#ffffff', 
                                               fg='#34495e', padx=30, pady=25, relief='solid', bd=1)
        self.frame_recomendacao.pack(fill='x', pady=(0, 15))
        
        self.label_faixa = tk.Label(self.frame_recomendacao, text="Aguardando cálculo...", 
                                   font=('Segoe UI', 28, 'bold'), bg='#ffffff', 
                                   fg='#95a5a6', pady=20)
        self.label_faixa.pack()
        
        self.label_probabilidades = tk.Label(self.frame_recomendacao, text="", 
                                            font=('Segoe UI', 11), bg='#ffffff', 
                                            fg='#34495e', justify='left')
        self.label_probabilidades.pack(pady=(10, 0))
        
        # ========== SEÇÃO 4: GRÁFICO DE MARGENS ==========
        self.frame_grafico = tk.LabelFrame(frame_direita, text="  Análise de Margens de Lucro  ", 
                                          font=('Segoe UI', 13, 'bold'), bg='#ffffff', 
                                          fg='#34495e', padx=20, pady=20, relief='solid', bd=1)
        self.frame_grafico.pack(fill='both', expand=True)
        
        # Placeholder inicial
        self.label_grafico_placeholder = tk.Label(self.frame_grafico, 
                                                  text="O gráfico aparecerá aqui após o cálculo", 
                                                  font=('Segoe UI', 12), bg='#ffffff', 
                                                  fg='#95a5a6', pady=100)
        self.label_grafico_placeholder.pack()
    
    def calcular(self):
        try:
            # Validar e coletar dados de entrada
            dados = {}
            for key, entry in self.campos_entrada.items():
                valor = entry.get().strip()
                if not valor:
                    messagebox.showwarning("Atenção", f"Preencha o campo: {key}")
                    return
                
                if key == 'dolar':
                    dados[key] = float(valor.replace(',', '.'))
                else:
                    dados[key] = int(valor)
            
            # Validar e coletar dados do produto
            produto = {}
            for key, entry in self.campos_produto.items():
                valor = entry.get().strip()
                if not valor:
                    messagebox.showwarning("Atenção", f"Preencha o campo: {key}")
                    return
                
                if key == 'quantidade':
                    produto[key] = int(valor)
                else:
                    produto[key] = float(valor.replace(',', '.'))
            
            # Fazer predição
            colunas = [
                'id_regiao',
                'dolar',
                'faixa_faturamento_anual',
                'faixa_idade_empresa',
                'faixa_n_lojas',
                'faixa_n_funcionarios',
                'faixa_capital_social',
                'faixa_total_produtos'
            ]
            
            df = pd.DataFrame([dados], columns=colunas)
            dados_scaled = self.scaler.transform(df)
            classe = self.modelo.predict(dados_scaled)[0]
            probabilidades = self.modelo.predict_proba(dados_scaled)[0]
            
            # Mapear classe para faixa de desconto
            faixas_desconto = {
                1: ('0% - 8%', '#3498db'),
                2: ('8% - 16%', '#f39c12'),
                3: ('16% - 24%', '#e74c3c')
            }
            
            faixa_texto, cor_faixa = faixas_desconto[classe]
            
            # Atualizar resultado da faixa recomendada
            self.label_faixa.config(text=faixa_texto, fg=cor_faixa)
            
            # Atualizar probabilidades
            prob_texto = "Distribuição de Probabilidades:\n\n"
            prob_texto += f"  Classe 1 (0-8%):      {probabilidades[0]:>6.1%}\n"
            prob_texto += f"  Classe 2 (8-16%):    {probabilidades[1]:>6.1%}\n"
            prob_texto += f"  Classe 3 (16-24%):  {probabilidades[2]:>6.1%}"
            
            self.label_probabilidades.config(text=prob_texto, font=('Consolas', 11))
            
            # Calcular margens: (preço - custos) / preço
            preco_lista = produto['preco_lista']
            custos = produto['custos_impostos']
            proposta_inicial = produto['valor_inicial']
            contraproposta = produto['contraproposta']
            
            margem_lista = ((preco_lista - custos) / preco_lista) * 100 if preco_lista > 0 else 0
            margem_inicial = ((proposta_inicial - custos) / proposta_inicial) * 100 if proposta_inicial > 0 else 0
            margem_contraproposta = ((contraproposta - custos) / contraproposta) * 100 if contraproposta > 0 else 0
            
            # Criar gráfico
            self.criar_grafico(margem_lista, margem_inicial, margem_contraproposta,
                             preco_lista, proposta_inicial, contraproposta)
            
        except ValueError as e:
            messagebox.showerror("Erro", "Verifique se todos os valores foram inseridos corretamente.")
        except Exception as e:
            messagebox.showerror("Erro", f"Erro ao processar: {str(e)}")
    
    def criar_grafico(self, margem_lista, margem_inicial, margem_contraproposta,
                     preco_lista, proposta_inicial, contraproposta):
        # Limpar frame anterior
        for widget in self.frame_grafico.winfo_children():
            widget.destroy()
        
        # Criar figura com estilo moderno
        fig = Figure(figsize=(7, 5.5), dpi=100, facecolor='white')
        ax = fig.add_subplot(111)
        
        categorias = ['Preço de Lista', 'Proposta Inicial\n(Vendedor)', 'Contraproposta\n(Cliente)']
        margens = [margem_lista, margem_inicial, margem_contraproposta]
        precos = [preco_lista, proposta_inicial, contraproposta]
        cores = ['#3498db', '#f39c12', '#e74c3c']
        
        # Criar barras com gradiente
        barras = ax.bar(categorias, margens, color=cores, alpha=0.85, 
                       edgecolor='#2c3e50', linewidth=2, width=0.6)
        
        # Adicionar valores nas barras
        for i, (barra, margem, preco) in enumerate(zip(barras, margens, precos)):
            altura = barra.get_height()
            
            # Texto com margem percentual
            ax.text(barra.get_x() + barra.get_width()/2., altura + max(margens)*0.02,
                   f'{margem:.1f}%',
                   ha='center', va='bottom', fontsize=14, fontweight='bold',
                   color=cores[i])
            
            # Texto com valor em reais
            ax.text(barra.get_x() + barra.get_width()/2., altura/2,
                   f'R$ {preco:.2f}',
                   ha='center', va='center', fontsize=10, fontweight='bold',
                   color='white', bbox=dict(boxstyle='round,pad=0.5', 
                                           facecolor='black', alpha=0.7))
        
        # Configurações do gráfico
        ax.set_ylabel('Margem de Lucro (%)', fontsize=13, fontweight='bold', color='#2c3e50')
        ax.set_title('Comparação de Margens\n(Preço - Custos) / Preço', 
                    fontsize=15, fontweight='bold', pad=20, color='#2c3e50')
        ax.set_ylim(0, max(margens) * 1.25)
        
        # Grid moderno
        ax.grid(axis='y', alpha=0.3, linestyle='--', linewidth=1)
        ax.set_axisbelow(True)
        
        # Linha base
        ax.axhline(y=0, color='#34495e', linewidth=2)
        
        # Estilo dos ticks
        ax.tick_params(axis='both', labelsize=10, colors='#2c3e50')
        
        # Remover bordas superiores e direitas
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_color('#34495e')
        ax.spines['bottom'].set_color('#34495e')
        
        fig.tight_layout()
        
        # Incorporar no tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.frame_grafico)
        canvas.draw()
        canvas.get_tk_widget().pack(fill='both', expand=True, padx=10, pady=10)


if __name__ == "__main__":
    root = tk.Tk()
    app = PredictorApp(root)
    root.mainloop()
