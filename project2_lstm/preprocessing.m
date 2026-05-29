%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 

%            PROJECT 2 - Applications of Artificial Intelligence
%
%    This work was carried out by the following students:
%
%                        Beatriz Guerra     103813
%                        Silvia Mastracci   123177
%
%    In this MATLAB code, the work is initiated with the preparation of
%    the data. It is prepared for later use in the .ipynb document. 

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%% 


% ------------------ Data Preprocessing and Preparation --------------------

% Only one of the muscle noise recordings is used for this study. 
% Two filters are applied at this stage.
% They were chosen after analyzing the signal in the corresponding time 
% and frequency domains.

clear
close all

load ../data/mam.mat
x=val(1,:);                   % only with the first line
x=x(:);                       % transformation from row to column vector
Fs=360;                       % sampling rate

t = (0:length(x)-1)/Fs;       % time vector

% Signal observation in the time domain
figure(1);
plot(t, x);
title('Original Signal');
xlim([0 1800]);
xlabel('Time (s)');
ylabel('Range'); 

x_wmean = x - mean(x);        % subtraction of the mean value --> to remove the DC component

% Welch Method
window = hamming(1024);                                  % Hamming window 
noverlap = 512;                                          % defines the overlap, in this case half of the data will be used in the next segment
nfft = 2048;                                             % defines the number of points used in the Fast Fourier Transform
                      
[pxx_x_wmean, f_x_wmean] = pwelch(x_wmean, window, noverlap, nfft, Fs);     % shows the distribution of signal power at different frequencies

% Signal observation in the frequency domain
figure(2);
plot(f_x_wmean, pxx_x_wmean);                              % 10*log10(pxx) --> conversion of power spectral density (PSD) into decibels (dB)
xlim([0 100]);
xlabel('Frequency (Hz)');
ylabel('Power Spectral Density');
title('After Removal of Mean');
grid on;

% High-Pass filter --> to attenuate low-frequency noise

[B,A]=butter(3,10/(Fs/2),'high');          
yy=filtfilt(B,A,x_wmean);   

[pxx_yy, f_yy] = pwelch(yy, window, noverlap, nfft, Fs);                     

figure(3);
subplot(2,1,1);
plot(f_x_wmean, pxx_x_wmean);                              
xlim([0 100]);
xlabel('Frequency (Hz)');
ylabel('Power Spectral Density');
title('After Removal of Mean');
grid on;

subplot(2,1,2);
plot(f_yy, pxx_yy);
xlim([0 100]);
xlabel('Frequency (Hz)');
ylabel('Power Spectral Density');
title('After Application of a High-Pass Filter');
grid on;

% Attenuation filter around 30 Hz
wo = 30/(Fs/2);                               % Normalized center frequency
bw = 2/(Fs/2);                                % Bandwidth 

d = designfilt('bandstopiir', 'FilterOrder', 2, 'HalfPowerFrequency1', 30-bw, 'HalfPowerFrequency2', 30+bw, 'DesignMethod', 'butter', 'SampleRate', Fs);

yy_filt = filtfilt(d, yy);

[pxx_yy_filt, f_yy_filt] = pwelch(yy_filt, window, noverlap, nfft, Fs);

figure(4);
subplot(2,1,1);
plot(f_yy, pxx_yy);
xlim([0 100]);
xlabel('Frequency (Hz)');
ylabel('Power Spectral Density');
title('After Application of a High-Pass Filter');
grid on;

subplot(2,1,2);
plot(f_yy_filt, pxx_yy_filt);
xlim([0 100]);
xlabel('Frequency (Hz)');
ylabel('Power Spectral Density');
title('After Application of a Filter (Around 30 Hz)');
grid on;

% Final signal observation in the time domain
figure(5)
plot(t, yy_filt);
title('Final signal after application of filters');
xlim([0 1800]);
xlabel('Time (s)');
ylabel('Range');

%%% ---------------------- SEGMENTATION -----------------------------------

% The main objective of the following section is to define the most
% appropriate value of p based on the observation of graphs constructed 
% from the ACF and PACF functions, in order to divide the data into a 
% final Hankel matrix. 

seg_size = 360;                                       % Size of each segment --> representing 1 second of the signal
num_seg = floor(length(yy_filt) / seg_size);          % Number of segments

acf=[];
pacf=[];
max_lags= floor(10 * log10(seg_size));                % Expression used to calculate the maximum number of lags

for i = 1:num_seg
    start_idx = (i-1)*seg_size + 1;
    end_idx = i*seg_size;
    segment = yy_filt(start_idx:end_idx);
    
    % Calculate ACF for the current segment
    acf(:,i)=autocorr(segment,max_lags);                      
    pacf(:,i)=parcorr(segment,max_lags);
    i
end

% Each matrix (ACF and PACF) has 26 rows (corresponding to the number of lags 1+ 25, the first corresponding to the autocorrelation with itself) and 1805 columns (number of segments)

% Visualization of ACF and PACF functions
vcrit = sqrt(2)*erfinv(0.95);                          % 95 % confidence level
% Limits of the confidence interval
lconf = -vcrit/sqrt(seg_size); 
upconf = vcrit/sqrt(seg_size);

figure(6);
subplot(1,2,1);
boxplot(acf');                                                                           
ax=axis;hold on;plot(ax(1:2),lconf*[1 1],'--k'),plot(ax(1:2),upconf*[1 1],'--k')
title('Autocorrelation Function (ACF)'); xlabel('Lags') ; ylabel('ACF')

subplot(1,2,2)
boxplot(pacf')
ax=axis;hold on;plot(ax(1:2),lconf*[1 1],'--k'),plot(ax(1:2),upconf*[1 1],'--k')
title('Partial Autocorrelation Function (PACF)'); xlabel('Lags') ; ylabel('PACF')

% A value of p as 12 was established

%%% ---------------------- Building the final matrix -------------------------

% The matrix to be built will have the following configuration, where p is equal to 12 and N corresponds to the size of the signal

%          {x1,x2,...,xp+1};
%          {x2,x3,...,xp+2};
%                 ...
%        {xN-p-1,xN-p-2,...,xN};

N = length(yy_filt);
p=  12;
H = hankel(yy_filt(1:N-p), yy_filt(N-p:N));

writematrix(H, '../data/muscle_noise_hankel.xlsx');   % output consumed by both notebooks







