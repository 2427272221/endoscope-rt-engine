#include "ffmpeg_media_io.hpp"
#include "osd_compositor.hpp"
#include "simd_color.hpp"

extern "C" {
#include <libavformat/avformat.h>
#include <libavcodec/avcodec.h>
#include <libswscale/swscale.h>
}
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now()-t).count(); }
double mean(const std::vector<double>& v) { return std::accumulate(v.begin(),v.end(),0.)/v.size(); }
double p95(std::vector<double> v) {
    std::sort(v.begin(),v.end()); const double n=(v.size()-1)*.95;
    const auto a=static_cast<std::size_t>(n), b=static_cast<std::size_t>(std::ceil(n));
    return v[a]+(v[b]-v[a])*(n-a);
}
struct Input {
    AVFormatContext* format=nullptr;
    AVCodecContext* codec=nullptr;
    AVFrame* frame=av_frame_alloc();
    AVPacket* packet=av_packet_alloc();
    SwsContext* sws=nullptr;
    ~Input() { sws_freeContext(sws); av_packet_free(&packet); av_frame_free(&frame);
               avcodec_free_context(&codec); avformat_close_input(&format); }
};
}
int main(int argc,char** argv) try {
    std::string video,json; int limit=242;
    for(int i=1;i<argc;++i) {
        const std::string key=argv[i];
        if(++i==argc) throw std::invalid_argument("missing value");
        if(key=="--video") video=argv[i]; else if(key=="--json") json=argv[i];
        else if(key=="--frames") limit=std::stoi(argv[i]); else throw std::invalid_argument("unknown option");
    }
    if(video.empty()||json.empty()||limit<1) throw std::invalid_argument("av7_probe --video PATH --json PATH --frames N");
    cv::setNumThreads(1);
    Input input;
    if(avformat_open_input(&input.format,video.c_str(),nullptr,nullptr)<0 ||
       avformat_find_stream_info(input.format,nullptr)<0) throw std::runtime_error("cannot demux clip");
    const int stream=av_find_best_stream(input.format,AVMEDIA_TYPE_VIDEO,-1,-1,nullptr,0);
    if(stream<0) throw std::runtime_error("no video stream");
    const auto* decoder=avcodec_find_decoder(input.format->streams[stream]->codecpar->codec_id);
    input.codec=avcodec_alloc_context3(decoder);
    if(!input.codec || avcodec_parameters_to_context(input.codec,input.format->streams[stream]->codecpar)<0)
        throw std::runtime_error("cannot configure decoder");
    input.codec->thread_count=1;
    if(avcodec_open2(input.codec,decoder,nullptr)<0) throw std::runtime_error("cannot open decoder");
    const int w=input.codec->width,h=input.codec->height;
    cv::Mat scalar(h,w,CV_8UC3),simd(h,w,CV_8UC3),sws(h,w,CV_8UC3),osd,dual;
    input.sws=sws_getContext(w,h,AV_PIX_FMT_YUV420P,w,h,AV_PIX_FMT_BGR24,SWS_BILINEAR,nullptr,nullptr,nullptr);
    if(!input.sws) throw std::runtime_error("cannot create swscale reference");
    rt::OsdCompositor compositor,aux;
    RtTelemetryP10 t{};
    auto& p6=t.p9.p8.p7.p6;
    std::memcpy(p6.ep_device_label,"CPU diagnostic",sizeof("CPU diagnostic"));
    p6.p5.physical.scale_calibrated=1; p6.p5.physical.physical_diameter_mm=8.5f;
    auto& mask=p6.p5.p4.p2.refinement;
    mask.contour_count=12;
    for(int j=0;j<12;++j) {
        mask.contour_x[j]=static_cast<float>(.46+.09*std::cos(j*6.283185307179586/12));
        mask.contour_y[j]=static_cast<float>(.49+.08*std::sin(j*6.283185307179586/12));
    }
    RtTrackInfo track{}; track.id=1; track.state=1; track.observed=1;
    std::vector<double> a,b,c,o,d;
    int maximum=0,frames=0; bool active=false,flushed=false;
    std::ofstream out(json); if(!out) throw std::runtime_error("cannot create JSON");
    out<<std::setprecision(12)<<std::boolalpha<<"{\"width\":"<<w<<",\"height\":"<<h<<",\"samples\":[";
    while(frames<limit) {
        const int received=avcodec_receive_frame(input.codec,input.frame);
        if(received==AVERROR(EAGAIN)) {
            bool sent=false;
            while(av_read_frame(input.format,input.packet)>=0) {
                if(input.packet->stream_index==stream) {
                    const int code=avcodec_send_packet(input.codec,input.packet);
                    av_packet_unref(input.packet);
                    if(code<0) throw std::runtime_error("decoder send failed");
                    sent=true; break;
                }
                av_packet_unref(input.packet);
            }
            if(!sent) {
                if(flushed) break;
                avcodec_send_packet(input.codec,nullptr); flushed=true;
            }
            continue;
        }
        if(received==AVERROR_EOF) break;
        if(received<0 || input.frame->format!=AV_PIX_FMT_YUV420P) throw std::runtime_error("requires decoded YUV420P");
        const auto convert=[&](cv::Mat& dest,bool enabled) {
            const auto start=Clock::now();
            const bool used=rt::convert_yuv420p_to_bgr24(input.frame->data[0],input.frame->data[1],input.frame->data[2],
                input.frame->linesize[0],input.frame->linesize[1],input.frame->linesize[2],dest.data,
                static_cast<std::ptrdiff_t>(dest.step),w,h,enabled);
            const double ms=elapsed(start); if(enabled) active=used; return ms;
        };
        double am,bm;
        if(frames%2) { bm=convert(simd,true); am=convert(scalar,false); }
        else { am=convert(scalar,false); bm=convert(simd,true); }
        uint8_t* dst[]={sws.data}; int stride[]={static_cast<int>(sws.step)};
        auto start=Clock::now();
        sws_scale(input.sws,input.frame->data,input.frame->linesize,0,h,dst,stride);
        const double cm=elapsed(start);
        maximum=std::max(maximum,static_cast<int>(cv::norm(scalar,simd,cv::NORM_INF)));
        track.x1=static_cast<float>(w*(.32+.025*std::sin(frames*.1))); track.y1=h*.33f;
        track.x2=track.x1+w*.24f; track.y2=track.y1+h*.24f;
        p6.p5.p4.p2.qc.withdrawal_status=(frames/20)%3;
        for(int q=0;q<4;++q) p6.p5.p4.radar.quadrant_coverage[q]=float(20+(frames*3+q*19)%80);
        const std::span<const RtTrackInfo> tracks(&track,1);
        aux.set_aux_frame(simd);
        if(frames==0) {
            for(int warm=0;warm<8;++warm) {
                compositor.render_into(simd,osd,t,tracks);
                aux.render_into(simd,dual,t,tracks);
            }
        }
        start=Clock::now(); compositor.render_into(simd,osd,t,tracks); const double om=elapsed(start);
        start=Clock::now(); aux.render_into(simd,dual,t,tracks); const double dm=elapsed(start);
        a.push_back(am); b.push_back(bm); c.push_back(cm); o.push_back(om); d.push_back(dm);
        if(frames) out<<',';
        out<<"{\"frame_index\":"<<frames<<",\"scalar_ms\":"<<am<<",\"avx2_ms\":"<<bm
           <<",\"sws_ms\":"<<cm<<",\"osd_ms\":"<<om<<",\"dual_osd_ms\":"<<dm<<'}';
        ++frames; av_frame_unref(input.frame);
    }
    if(frames!=limit) throw std::runtime_error("clip shorter than requested");
    out<<"],\"frames\":"<<frames<<",\"yuv_simd_active\":"<<active<<",\"max_channel_error\":"<<maximum
       <<",\"scalar_mean_ms\":"<<mean(a)<<",\"avx2_mean_ms\":"<<mean(b)<<",\"sws_mean_ms\":"<<mean(c)
       <<",\"scalar_avx2_speedup\":"<<mean(a)/mean(b)<<",\"sws_avx2_speedup\":"<<mean(c)/mean(b)
       <<",\"osd_mean_ms\":"<<mean(o)<<",\"osd_p95_ms\":"<<p95(o)
       <<",\"dual_osd_mean_ms\":"<<mean(d)<<",\"dual_osd_p95_ms\":"<<p95(d)<<"}\n";
    if(!out) throw std::runtime_error("cannot write JSON");
    return 0;
} catch(const std::exception& e) { std::cerr<<"av7_probe: "<<e.what()<<'\n'; return 1; }
