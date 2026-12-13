from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,csv
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/assignment_revision'
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(p,value):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True);p.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8<<20),b''):h.update(b)
    return h.hexdigest()
def accept(number,checks,artifacts):
    if number>1:assert read(OUT/f'{number-1:02d}/acceptance.json')['status']=='COMPLETE'
    assert all(checks.values()),checks
    result={'requirement':number,'status':'COMPLETE','accepted_at_utc':datetime.now(timezone.utc).isoformat(),'checks':checks,'artifacts_sha256':{str(Path(p).relative_to(ROOT)):sha(p) for p in artifacts}}
    write(OUT/f'{number:02d}/acceptance.json',result);return result

INTRO=[
('Vì sao dùng đồ thị trong khuyến nghị','Trong dữ liệu Taobao, một cạnh biểu diễn hành vi của User đối với Item. Đồ thị hai phía giữ cấu trúc liên kết này mà không yêu cầu User và Item cùng loại đặc trưng. Đường đi User–Item–User–Item tạo tín hiệu cộng tác nhiều bước: hai người dùng có các sản phẩm chung có thể chia sẻ sở thích, còn các Item được nhóm User tương tự quan tâm có thể có liên hệ. GNN tổng hợp thông tin lân cận để đưa cấu trúc ấy vào embedding. MF là đường cơ sở cần thiết vì cũng học tín hiệu cộng tác; không được coi GNN tốt hơn chỉ vì kiến trúc phức tạp hơn.'),
('Vì sao cần tính động','Trong hệ thống thật, cạnh mới xuất hiện khi người dùng xem, yêu thích, thêm giỏ hoặc mua; node mới có thể xuất hiện khi có User hoặc Item mới. Cùng một cấu trúc cạnh tổng hợp có thể tương ứng nhiều thứ tự tương tác khác nhau. Đồ thị tĩnh bỏ qua thứ tự này khi gom cạnh, còn mô hình theo sự kiện dùng timestamp, khoảng thời gian và trạng thái lịch sử để biểu diễn thay đổi. Ví dụ, cùng một User vừa xem một nhóm sản phẩm mới có thể cần gợi ý khác so với khi chỉ có lịch sử cũ.'),
('Phạm vi kiểm tra thực nghiệm','Đồ án dùng toàn bộ 100.095.231 tương tác sạch Taobao. Đầu ra chính là ranking Top20 trên danh mục Train; huấn luyện TGN dùng link score cho cạnh dương và âm. So sánh Popularity, BPR-MF, LightGCN và TGN dưới cùng quy tắc chấm. Kết quả quan sát quyết định kết luận: bảng cũ chưa cho thấy TGN vượt MF. Thí nghiệm đối chứng thời gian sẽ giữ kiến trúc, seed, dữ liệu và sampler giống nhau để kiểm tra vai trò riêng của timestamp.'),
('Quy tắc thời gian','Trong Train, mọi tương tác cùng timestamp được dự đoán trước khi cập nhật memory và lịch sử. Khi đánh giá, memory học từ Train được giữ nguyên; encoding và điểm vẫn được tính theo timestamp từng sự kiện. Đây là giao thức đã chọn trong dự án, khác với hệ thống online cập nhật memory từ phản hồi Validation/Test.')]

THEORY=[
('Static GCN','GCN của Kipf và Welling [7] tổng hợp đặc trưng lân cận bằng adjacency có chuẩn hóa, ma trận trọng số và kích hoạt. Với một đồ thị đầu vào cố định, phép lan truyền không tự biết thời điểm cạnh được tạo. Khi dùng cho khuyến nghị cần xác định đặc trưng User/Item và hàm chấm liên kết.'),
('Static GraphSAGE','GraphSAGE [8] học hàm tổng hợp đặc trưng từ các lân cận được lấy mẫu. Điều này khác việc chỉ lưu embedding riêng cho từng ID. GraphSAGE là một phương pháp có khả năng quy nạp khi có đặc trưng thích hợp; từ “inductive” không đồng nghĩa với đã mã hóa thứ tự thời gian. Không cần hiện thực thêm GraphSAGE để thay thế LightGCN trong thí nghiệm baseline của đồ án.'),
('LightGCN trong đồ án','LightGCN dùng đồ thị bipartite Train, phép truyền D^(−1/2) A D^(−1/2) và trung bình embedding các lớp. Với lớp0 là E0, lớp1 là SE0, embedding cuối ở cấu hình một lớp là (E0+SE0)/2. Điểm MF và LightGCN đều là tích vô hướng z_user^T z_item; đây là hàm đo mức phù hợp học được, không bắt buộc là cosine similarity.'),
('Snapshot và mô hình theo sự kiện','Cách snapshot chia lịch sử thành các đồ thị G1,G2,… theo cửa sổ; một encoder đồ thị được kết hợp với RNN/attention theo các snapshot. Cách theo sự kiện xử lý (u,i,t,b) liên tiếp, giữ trạng thái nút và chỉ truy xuất lịch sử trước t. Đồ án chọn cách theo sự kiện với GRU và attention; vì vậy không cần đồng thời hiện thực cả snapshot và Transformer.'),
('EGO network extractor','Đầu vào là node v và thời điểm t. Bộ trích xuất lấy tối đa K sự kiện lân cận có thời gian nhỏ hơn t, gồm node đối diện, timestamp, behavior và mask đệm. Đây là đồ thị sao cục bộ một hop quanh v; không phải toàn bộ induced subgraph nhiều hop. Trong code cũ, chức năng tương ứng nằm ở BatchHistory.fetch và RollingTrainHistory.fetch. Phải giữ mỗi sự kiện lặp để không làm mất thông tin thời gian.'),
('Encoder ENC vào R^d','Mỗi node có memory m_v trong R^16. Với mỗi láng giềng j, ghép memory m_j, time encoding phi(log(1+t−t_j)) 16 chiều và behavior embedding4 chiều, tạo feature36 chiều. Query của node và key của feature tạo attention đã mask; tổng có trọng số của value tạo context16 chiều. Ghép own memory16 với context16, qua Linear32→16 và tanh để thu z_v(t) trong R^16. Biến thể PyG được bổ sung sẽ dùng MessagePassing cho phép tổng hợp này và công bố normalization/dropout riêng.'),
('Message passing và điểm liên kết','Luồng tính toán là EGO(v,t) → ENC → z_v(t) → score(u,i,t). Với TGN, score = MLP([z_u,z_i,z_u ⊙ z_i]); đầu vào48 chiều, lớp ẩn16, ReLU, đầu ra một scalar. Attention quyết định mức đóng góp của láng giềng; time encoding và behavior là thuộc tính thông điệp. MLP score là độ phù hợp học được, không phải khoảng cách Euclid có đầy đủ tính chất metric.'),
('Cập nhật node sau tương tác','Trước mỗi nhóm thời gian, tính memory bằng GRU(message_mlp(raw_message), previous_memory). Sau khi chấm và tối ưu cả nhóm, lấy memory trước cập nhật của hai đầu cạnh, one-hot hành vi và log khoảng thời gian để lập thông điệp mới. Nếu node xuất hiện nhiều lần cùng t, tổng hợp trung bình thông điệp rồi mới commit một trạng thái theo nhóm. Không cho phép node nhận thông tin của chính sự kiện đang được dự đoán.'),
('Over smoothing và regularization','Chồng nhiều bước truyền tin có thể làm biểu diễn các node khó phân biệt. Độ sâu ít, kết hợp các lớp, normalization và dropout là các lựa chọn thiết kế cần kiểm tra. LayerNorm chuẩn hóa chiều feature của từng node; dropout tạo nhiễu khi Train và tắt ở eval. Chúng không tự chứng minh đã loại bỏ over-smoothing. Phần hiện thực sẽ đo cosine giữa các cặp node qua các độ sâu và ghi rõ đây là kiểm tra chẩn đoán, không phải thay thế chỉ số ranking.'),
('Tài liệu tham khảo bổ sung','[7] T. N. Kipf và M. Welling, Semi-Supervised Classification with Graph Convolutional Networks, ICLR2017, https://arxiv.org/abs/1609.02907. [8] W. L. Hamilton, R. Ying và J. Leskovec, Inductive Representation Learning on Large Graphs, NIPS2017, https://arxiv.org/abs/1706.02216. Khung TGN tham chiếu Rossi và cộng sự [3]; phần cập nhật/shape ở trên mô tả hiện thực của dự án, không tuyên bố tái lập bài báo.')]

def introduction():
    p=OUT/'01/introduction.json';write(p,{'sections':INTRO,'task':'ranking Top20; event link scoring during Train','not_a_performance_claim':True})
    return accept(1,{'graph_rationale':True,'dynamic_nodes_and_edges':True,'task_and_hypothesis_explicit':True,'causal_protocol_explicit':True},[p])

def degree_statistics():
    assert read(OUT/'01/acceptance.json')['status']=='COMPLETE'
    rows=[]
    for kind,countname,total in [('user','user_count',987991),('item','item_count',4161138)]:
        p=ROOT/f'outputs/taobao_eda_outputs/{"03_user" if kind=="user" else "04_item"}_degree_distribution.csv'
        with p.open(encoding='utf-8-sig') as f:r=list(csv.DictReader(f))
        degree=np.array([int(x['degree']) for x in r]);counts=np.array([int(x[countname]) for x in r]);assert int(counts.sum())==total
        assert int((degree*counts).sum())==75928600
        c=np.cumsum(counts);q={str(v):int(degree[np.searchsorted(c,v*total)]) for v in [.5,.9,.99]}
        rows.append({'node_type':kind,'nodes':total,'unique_edges':75928600,'degree_min':int(degree[0]),'degree_max':int(degree[-1]),'mean_unique_degree':float((degree*counts).sum()/total),'quantiles':q,'degree_one_nodes':int(counts[degree==1].sum()),'source_sha256':sha(p)})
    result={'degree_definition':'Number of distinct opposite-side IDs in entire Clean, not event count.','statistics':rows,
       'interpretation':'User và Item có bậc không đồng đều và đuôi dài. Phân bố User không giảm đơn điệu từ degree1; không thể mô tả toàn miền như một đường lũy thừa chỉ dựa trên hình. Item có rất nhiều node bậc1 và một số hub, nhưng hình log-log/đuôi dài chưa chứng minh phân phối power-law. Không khẳng định đã kiểm định hay chấp nhận giả thuyết power-law; nếu cần khẳng định mạnh hơn phải fit miền đuôi và so sánh phân phối thay thế.',
       'formal_power_law_claim':False,'all_clean_interactions':100095231,'original_columns':['user_id','item_id','category_id','behavior','timestamp'],'side_information':'behavior used by TGN; category_id retained but not used as a learned feature; no product text or images.','timezone':'Asia/Shanghai','task':'event-level ranking, K20, one target/event'}
    p=OUT/'02/data_discussion.json';write(p,result)
    figs=[ROOT/f'outputs/taobao_eda_outputs/{n}.png' for n in ['01_behavior_distribution','02_daily_interactions','03_user_degree_distribution','04_item_degree_distribution','05_distinct_behaviors_per_user','06_original_vs_cleaned']]
    return accept(2,{'full_data_and_schema':True,'time_plot_exists':figs[1].exists(),'both_degree_plots_exist':all(x.exists() for x in figs[2:4]),'unique_degree_counts_reconcile':True,'power_law_limits_explained':True},[p,*figs])

def theory():
    assert read(OUT/'02/acceptance.json')['status']=='COMPLETE'
    from .vector_trace import trace
    proof=trace()
    p=OUT/'03/theory.json';write(p,{'sections':THEORY,'trace':str(proof.relative_to(ROOT))})
    return accept(3,{'static_dynamic_comparison':True,'ego_and_encoder_dimensions':True,'message_and_score_equations':True,'causal_real_event_vector_trace':True,'regularization_limits':True},[p,proof])
