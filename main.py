import chess
import random
import time
import numpy as np
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from concurrent.futures import ProcessPoolExecutor
try:
    import pygame
    from pygame import gfxdraw
except Exception as e:
    print("Pygame is required for this version. Install with: pip install pygame")
    raise
import multiprocessing as mp
mp.set_start_method('spawn', force=True)


if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    print("CUDA not available. Exiting.")
    sys.exit(1)  # Exit the program with error code 1

def predict_value(vf, board):
    phi = extract_features(board)
    phi_tensor = torch.tensor(phi, dtype=torch.float32, device=device)
    with torch.no_grad():
        v = vf(phi_tensor).cpu().item()
    return v, phi


NUM_SELFPLAY_GAMES = 10000
MAX_GAME_LENGTH = 4000
EPSILON_TRAIN = 0.05
EPSILON_PLAY = 0.0
LR = 0.001
GAMMA = 1.0
WEIGHTS_FILE = 'weights.pt'

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
SQUARE_SIZE = 64
BOARD_SIZE = SQUARE_SIZE * 8
INFO_WIDTH = 300
WINDOW_WIDTH = BOARD_SIZE + INFO_WIDTH
WINDOW_HEIGHT = BOARD_SIZE
FPS = 30
PIECE_VALUES = {
    chess.PAWN: 1.0,
    chess.KNIGHT: 3.0,
    chess.BISHOP: 3.0,
    chess.ROOK: 5.0,
    chess.QUEEN: 9.0,
    chess.KING: 0.0
}
PST_PAWN = np.array([
     0,  0,  0,  0,  0,  0,  0,  0,
     5, 10, 10,-20,-20, 10, 10,  5,
     5, -5,-10,  0,  0,-10, -5,  5,
     0,  0,  0, 20, 20,  0,  0,  0,
     5,  5, 10, 25, 25, 10,  5,  5,
    10, 10, 20, 30, 30, 20, 10, 10,
    50, 50, 50, 50, 50, 50, 50, 50,
     0,  0,  0,  0,  0,  0,  0,  0
], dtype=float)
PST_KNIGHT = np.array([
   -50,-40,-30,-30,-30,-30,-40,-50,
   -40,-20,  0,  5,  5,  0,-20,-40,
   -30,  5, 10, 15, 15, 10,  5,-30,
   -30,  0, 15, 20, 20, 15,  0,-30,
   -30,  5, 15, 20, 20, 15,  5,-30,
   -30,  0, 10, 15, 15, 10,  0,-30,
   -40,-20,  0,  0,  0,  0,-20,-40,
   -50,-40,-30,-30,-30,-30,-40,-50
], dtype=float)
PST_PAWN = (PST_PAWN - np.mean(PST_PAWN)) / (np.std(PST_PAWN) + 1e-9)
PST_KNIGHT = (PST_KNIGHT - np.mean(PST_KNIGHT)) / (np.std(PST_KNIGHT) + 1e-9)
def extract_features(board: chess.Board):
    mat = 0.0
    for piece_type, value in PIECE_VALUES.items():
        mat += value * (len(board.pieces(piece_type, chess.WHITE)) - len(board.pieces(piece_type, chess.BLACK)))
    white_moves = 0
    black_moves = 0
    if board.turn == chess.WHITE:
        white_moves = board.legal_moves.count()
        board.push(chess.Move.null())
        black_moves = board.legal_moves.count()
        board.pop()
    else:
        black_moves = board.legal_moves.count()
        board.push(chess.Move.null())
        white_moves = board.legal_moves.count()
        board.pop()
    mobility = white_moves - black_moves
    wk = board.king(chess.WHITE)
    bk = board.king(chess.BLACK)
    white_king_attackers = len(board.attackers(chess.BLACK, wk)) if wk is not None else 0
    black_king_attackers = len(board.attackers(chess.WHITE, bk)) if bk is not None else 0
    king_safety = black_king_attackers - white_king_attackers
    pst_score = 0.0
    for sq in chess.SQUARES:
        piece = board.piece_type_at(sq)
        if piece == chess.PAWN:
            color = board.color_at(sq)
            val = PST_PAWN[sq]
            pst_score += val if color == chess.WHITE else -val
        elif piece == chess.KNIGHT:
            color = board.color_at(sq)
            val = PST_KNIGHT[sq]
            pst_score += val if color == chess.WHITE else -val
    feats = np.array([mat, mobility * 0.1, king_safety * 0.5, pst_score * 0.01], dtype=float)
    return feats

class NNValueFunction(nn.Module):
    def __init__(self, n_features=4, hidden_dim=64):
        super().__init__()
        self.fc1 = nn.Linear(n_features, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, 1)
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)
    def save(self, path):
        torch.save(self.state_dict(), path)
    def load(self, path):
        self.load_state_dict(torch.load(path))

def predict_value_batch(vf, boards):
    """Predict values for multiple boards at once"""
    features = [extract_features(b) for b in boards]
    # ✅ BETTER: Use from_numpy (zero-copy)
    phi_array = np.array(features, dtype=np.float32)
    phi_tensor = torch.from_numpy(phi_array).to(device)
    with torch.no_grad():
        values = vf(phi_tensor).cpu().numpy()
    return values

def choose_move_eps_greedy_batched(board: chess.Board, vf: NNValueFunction, epsilon=0.1):
    legal = list(board.legal_moves)
    if not legal:
        return None
    if random.random() < epsilon:
        return random.choice(legal)
    
    # Evaluate all moves in one batch
    boards_after_moves = []
    for m in legal:
        board.push(m)
        boards_after_moves.append(board.copy())
        board.pop()
    
    values = predict_value_batch(vf, boards_after_moves)
    
    mover_color = board.turn
    if mover_color == chess.WHITE:
        best_idx = np.argmax(values)
    else:
        best_idx = np.argmin(values)
    
    return legal[best_idx]


def self_play_game(vf: NNValueFunction, epsilon=EPSILON_TRAIN, max_moves=MAX_GAME_LENGTH):
    board = chess.Board()
    history = []
    move_count = 0
    while not board.is_game_over() and move_count < max_moves:
        val, phi = predict_value(vf, board)  # <-- changed here
        move = choose_move_eps_greedy_batched(board, vf, epsilon)
        if move is None:
            break
        board.push(move)
        history.append(phi)
        move_count += 1
    result = board.result(claim_draw=True)
    if result == '1-0':
        reward = 1.0
    elif result == '0-1':
        reward = -1.0
    else:
        reward = 0.0
    return history, reward

def play_single_game(vf, epsilon):
    return self_play_game(vf, epsilon)

def train_selfplay_parallel(num_games=NUM_SELFPLAY_GAMES, batch_size=1, epsilon=EPSILON_TRAIN, lr=LR):
    vf = NNValueFunction().to(device)
    optimizer = optim.Adam(vf.parameters(), lr=lr)
    stats = {'wins':0, 'losses':0, 'draws':0}

    # ✅ Load existing weights if available
    if os.path.exists(WEIGHTS_FILE):
        try:
            vf.load(WEIGHTS_FILE)
            print(f"Loaded existing weights from {WEIGHTS_FILE}")
        except Exception as e:
            print(f"Failed to load weights: {e}")

    games_done = 0
    with ProcessPoolExecutor() as executor:
        while games_done < num_games:
            current_batch_size = min(batch_size, num_games - games_done)
            futures = [executor.submit(play_single_game, vf, epsilon) for _ in range(current_batch_size)]
            results = [f.result() for f in futures]

            phis_all = []
            rewards_all = []
            for history, reward in results:
                phis_all.extend(reversed(history))
                rewards_all.extend([reward] * len(history))

                # Update stats
                if reward == 1.0:
                    stats['wins'] += 1
                    # ✅ Save weights immediately on win
                    vf.save(f'w {WEIGHTS_FILE}')
                    print(f"Win detected! Weights saved at game {games_done + 1}")
                elif reward == -1.0:
                    stats['losses'] += 1
                else:
                    stats['draws'] += 1

            input_batch = torch.tensor(phis_all, dtype=torch.float32, device=device)
            target_batch = torch.tensor(rewards_all, dtype=torch.float32, device=device).unsqueeze(1)

            optimizer.zero_grad()
            preds = vf(input_batch)
            loss = ((preds - target_batch) ** 2).mean()
            loss.backward()
            optimizer.step()

            games_done += current_batch_size
            print(f"Trained games {games_done}/{num_games} — stats {stats}")

    # Save final weights at the end
    vf.save(WEIGHTS_FILE)
    print(f"Training complete. Final weights saved to {WEIGHTS_FILE}")
    return vf



def train_selfplay(num_games=NUM_SELFPLAY_GAMES, epsilon=EPSILON_TRAIN, lr=LR):
    vf = NNValueFunction().to(device)
    optimizer = optim.Adam(vf.parameters(), lr=lr)
    stats = {'wins':0, 'losses':0, 'draws':0}
    for g in range(1, num_games+1):
        history, reward = self_play_game(vf, epsilon=epsilon)
        # Replace loop over history with batch training:
        phis = [torch.tensor(phi, dtype=torch.float32, device=device) for phi in reversed(history)]
        targets = torch.full((len(phis), 1), reward, dtype=torch.float32, device=device)

        input_batch = torch.stack(phis)

        optimizer.zero_grad()
        preds = vf(input_batch)
        loss = ((preds - targets) ** 2).mean()
        loss.backward()
        optimizer.step()
        if reward == 1.0:
            stats['wins'] += 1
        elif reward == -1.0:
            stats['losses'] += 1
        else:
            stats['draws'] += 1
        if g % 50 == 0 or g == 1 or g == num_games:
            print(f"Train {g}/{num_games} — result {reward} — stats {stats}")
        if g % 10000 == 0:
            vf.save(f'weights_checkpoint_{g}.pt')

    vf.save(WEIGHTS_FILE.replace('.npz', '.pt'))
    return vf

def sq_to_xy(sq):
    file = chess.square_file(sq)
    rank = chess.square_rank(sq)
    x = file * SQUARE_SIZE
    y = (7 - rank) * SQUARE_SIZE
    return x, y
WHITE_COLOR = (240, 217, 181)
BLACK_COLOR = (181, 136, 99)
HIGHLIGHT = (120, 200, 120)
WHITE_PIECE = (255,255,255)
BLACK_PIECE = (40,40,40)

def draw_board(screen, board: chess.Board, last_move=None):
    for rank in range(8):
        for file in range(8):
            sq = chess.square(file, 7-rank)
            x = file * SQUARE_SIZE
            y = rank * SQUARE_SIZE
            color = WHITE_COLOR if (file+rank) % 2 == 0 else BLACK_COLOR
            rect = pygame.Rect(x, y, SQUARE_SIZE, SQUARE_SIZE)
            pygame.draw.rect(screen, color, rect)
    if last_move is not None:
        try:
            from_sq = last_move.from_square
            to_sq = last_move.to_square
            fx, fy = sq_to_xy(from_sq)
            tx, ty = sq_to_xy(to_sq)
            pygame.draw.rect(screen, HIGHLIGHT, (fx, fy, SQUARE_SIZE, SQUARE_SIZE), 4)
            pygame.draw.rect(screen, HIGHLIGHT, (tx, ty, SQUARE_SIZE, SQUARE_SIZE), 4)
        except Exception:
            pass
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece is None:
            continue
        x, y = sq_to_xy(sq)
        center = (x + SQUARE_SIZE//2, y + SQUARE_SIZE//2)
        radius = SQUARE_SIZE//2 - 6
        color = WHITE_PIECE if piece.color == chess.WHITE else BLACK_PIECE
        pygame.gfxdraw.filled_circle(screen, center[0], center[1], radius, color)
        pygame.gfxdraw.aacircle(screen, center[0], center[1], radius, color)
        symbol = piece.symbol().upper()
        text = FONT.render(symbol, True, (0,0,0) if piece.color==chess.WHITE else (255,255,255))
        text_rect = text.get_rect(center=center)
        screen.blit(text, text_rect)
        
def draw_info_panel(screen, vf: NNValueFunction, paused, game_count, status_text):
    x0 = BOARD_SIZE
    rect = pygame.Rect(x0, 0, INFO_WIDTH, WINDOW_HEIGHT)
    pygame.draw.rect(screen, (230,230,230), rect)
    
    # Get a sample of the network's parameters
    param_str = "NN weights (sample):"
    for name, param in list(vf.named_parameters())[:2]:
        param_str += f"\n{name}: shape {tuple(param.shape)}"
    
    lines = [
        f"Self-play RL (Neural Net)",
        f"", 
        param_str,
        f"",
        f"Controls:",
        f"SPACE: pause/resume",
        f"S: step one move",
        f"R: retrain (overwrite {WEIGHTS_FILE})",
        f"N: new game",
        f"Q/Esc: quit",
        f"",
        f"Status:",
        status_text,
        f"",
        f"Games trained: {game_count}",
    ]
    y = 8
    for line in lines:
        surf = SMALL_FONT.render(line, True, (20,20,20))
        screen.blit(surf, (x0+8, y))
        y += 20


def main():
    # Use PyTorch NNValueFunction and GPU device
    WEIGHTS_FILE = 'weights.pt'
    vf = NNValueFunction().to(device)
    trained_games = NUM_SELFPLAY_GAMES

    # if os.path.exists(WEIGHTS_FILE):
    #     try:
    #         vf.load(WEIGHTS_FILE)
    #         print(f"Loaded weights from {WEIGHTS_FILE}")
    #     except Exception as e:
    #         print("Failed to load weights, training instead:", e)
    #         vf = train_selfplay_parallel()           # Returns a trained NNValueFunction
    #         vf.save(WEIGHTS_FILE)
    #         print(f"Saved weights to {WEIGHTS_FILE}")
    # else:
    #     print(f"No weights file found. Training for {NUM_SELFPLAY_GAMES} self-play games...")
    #     print(f"Saved weights to {WEIGHTS_FILE}")
    # vf = train_selfplay_parallel()
    # vf.save(WEIGHTS_FILE)
    vf.load(WEIGHTS_FILE)
    board = chess.Board()
    last_move = None
    running = True
    paused = False
    step_once = False
    status_text = 'Ready'
    game_count = trained_games
    move_delay = 0.25
    last_move_time = 0.0
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_s:
                    step_once = True
                    paused = True
                elif event.key == pygame.K_r:
                    status_text = 'Retraining...'
                    pygame.display.flip()
                    vf = train_selfplay_parallel()
                    vf.save(WEIGHTS_FILE)
                    status_text = 'Retrained and saved.'
                    game_count += NUM_SELFPLAY_GAMES
                elif event.key == pygame.K_n:
                    board = chess.Board()
                    last_move = None
                    status_text = 'New game started.'
                elif event.key == pygame.K_q or event.key == pygame.K_ESCAPE:
                    running = False
        now = time.time()
        should_move = (not paused and (now - last_move_time) > move_delay) or step_once
        if should_move and not board.is_game_over():
            move = choose_move_eps_greedy_batched(board, vf, EPSILON_PLAY)
            if move is None:
                status_text = 'No legal moves.'
            else:
                board.push(move)
                last_move = move
                status_text = f"Move: {move}"
                last_move_time = now
            step_once = False
        if board.is_game_over():
            res = board.result(claim_draw=True)
            status_text = f"Game over: {res}  -- press N for new game"
            paused = True
        SCREEN.fill((200,200,200))
        draw_board(SCREEN, board, last_move)
        draw_info_panel(SCREEN, vf, paused, game_count, status_text)
        pygame.display.flip()
        CLOCK.tick(FPS)
    pygame.quit()

if __name__ == '__main__':
    pygame.init()
    FONT = pygame.font.SysFont('Arial', 28)
    SMALL_FONT = pygame.font.SysFont('Arial', 16)
    SCREEN = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    pygame.display.set_caption('Micro Chess Self-play RL (Pygame UI)')
    CLOCK = pygame.time.Clock()
    main()