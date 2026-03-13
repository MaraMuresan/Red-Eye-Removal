// OpenCVApplication.cpp : Defines the entry point for the console application.
//

#include "stdafx.h"
#include "common.h"
#include <opencv2/core/utils/logger.hpp>
#include "opencv2/objdetect/objdetect.hpp"
#include <math.h> 
#include <random>
#include <queue>
#include <algorithm>

wchar_t* projectPath;

typedef struct {
	int i, j; //point's coordinates
} ContourPoint;

int dx[8] = { 1, 1, 0, -1, -1, -1, 0, 1 };
int dy[8] = { 0, -1, -1, -1, 0, 1, 1, 1 };

String eyes_cascade_name = "haarcascade_eye.xml";
CascadeClassifier eyes_cascade;

/* Histogram display function - display a histogram using bars (simlilar to L3 / Image Processing)
Input:
name - destination (output) window name
hist - pointer to the vector containing the histogram values
hist_cols - no. of bins (elements) in the histogram = histogram image width
hist_height - height of the histogram image
Call example:
showHistogram ("MyHist", hist_dir, 255, 200);
*/
void showHistogram(const std::string& name, int* hist, const int  hist_cols, const int hist_height)
{
	Mat imgHist(hist_height, hist_cols, CV_8UC3, CV_RGB(255, 255, 255)); // constructs a white image

	//computes histogram maximum
	int max_hist = 0;
	for (int i = 0; i<hist_cols; i++)
	if (hist[i] > max_hist)
		max_hist = hist[i];
	double scale = 1.0;
	scale = (double)hist_height / max_hist;
	int baseline = hist_height - 1;

	for (int x = 0; x < hist_cols; x++) {
		Point p1 = Point(x, baseline);
		Point p2 = Point(x, baseline - cvRound(hist[x] * scale));
		line(imgHist, p1, p2, CV_RGB(255, 0, 255)); // histogram bins colored in magenta
	}

	imshow(name, imgHist);
}

Mat histogramEqualization(Mat src) 
{
	int height = src.rows;
	int width = src.cols;
	Mat output = Mat(height, width, CV_8UC1);

	int M = height * width;

	int* h;
	h = (int*)calloc(256, sizeof(int));

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			uchar reading = src.at<uchar>(i, j);
			h[reading]++;
		}
	}

	float* pr;
	pr = (float*)calloc(256, sizeof(float));

	for (int i = 0; i < 256; i++) {
		pr[i] = (float)h[i] / M;
	}

	float* pc;
	pc = (float*)calloc(256, sizeof(float));

	pc[0] = ((float)h[0] / M);

	for (int i = 1; i < 256; i++) {
		pc[i] = pc[i - 1] + ((float)h[i] / M);
	}

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			uchar reading = src.at<uchar>(i, j);
			output.at<uchar>(i, j) = 255 * pc[reading];
		}
	}

	return output;
}

void histogramEqualizationPrint() 
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src = imread(fname, IMREAD_GRAYSCALE);
		int height = src.rows;
		int width = src.cols;
		Mat output = Mat(height, width, CV_8UC1);

		int* h;
		h = (int*)calloc(256, sizeof(int));

		for (int i = 0; i < height; i++)
		{
			for (int j = 0; j < width; j++)
			{
				uchar reading = src.at<uchar>(i, j);
				h[reading]++;
			}
		}

		output = histogramEqualization(src);

		int* histEq;
		histEq = (int*)calloc(256, sizeof(int));

		for (int i = 0; i < height; i++)
		{
			for (int j = 0; j < width; j++)
			{
				uchar reading = output.at<uchar>(i, j);
				histEq[reading]++;
			}
		}

		imshow("Input image", src);
		showHistogram("Initial histogram", h, 256, 200);
		imshow("After equalization", output);
		showHistogram("Equalized histogram", histEq, 256, 200);

		waitKey();
	}
}

std::vector<Rect> detectEyes(Mat src)
{
	_wchdir(projectPath);

	if (!eyes_cascade.load(eyes_cascade_name)) {
		printf("Error loading Haar Cascade\n");
		waitKey(500);
		return std::vector<Rect>();
	}

	Mat dst_gray, dst_gray_eq;
	cvtColor(src, dst_gray, COLOR_BGR2GRAY);
	dst_gray_eq = histogramEqualization(dst_gray); 

	std::vector<Rect> eyes;
	eyes_cascade.detectMultiScale(dst_gray_eq, eyes, 1.1, 4, 0 | CASCADE_SCALE_IMAGE, Size(80, 80));
	
	return eyes;
}

void detectEyesPrint() 
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);
		Mat dst = src.clone();

		std::vector<Rect> eyes = detectEyes(src);

		for (size_t i = 0; i < eyes.size(); i++)
		{
			Point center(eyes[i].x + eyes[i].width * 0.5, eyes[i].y + eyes[i].height * 0.5);
			int radius = cvRound((eyes[i].width + eyes[i].height) * 0.25);
			circle(dst, center, radius, Scalar(255, 0, 0), 4, 8, 0);
		}

		imshow("Input image", src);
		imshow("Eyes detection", dst);
		waitKey();
	}
}

void HSV(Mat src, Mat& H, Mat& S, Mat& V) 
{
	int height = src.rows;
	int width = src.cols;
	H = Mat(height, width, CV_8UC1);
	S = Mat(height, width, CV_8UC1);
	V = Mat(height, width, CV_8UC1);

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			Vec3b reading = src.at<Vec3b>(i, j);
			float b = reading[0] / 255.0f;
			float g = reading[1] / 255.0f;
			float r = reading[2] / 255.0f;

			float M = max(r, g, b);
			float m = min(r, g, b);
			float C = M - m;

			//Value
			float v = M;

			//Saturation
			float s;
			if (v != 0) s = C / v;
			else s = 0; //black

			//Hue
			float h;
			if (C != 0) {
				if (M == r) h = 60 * (g - b) / C;
				if (M == g) h = 120 + 60 * (b - r) / C;
				if (M == b) h = 240 + 60 * (r - g) / C;
			}
			else h = 0; // grayscale

			if (h < 0)h = h + 360;

			//Normalize
			h = h * 255 / 360;
			s = s * 255;
			v = v * 255;

			H.at<uchar>(i, j) = h;
			S.at<uchar>(i, j) = s;
			V.at<uchar>(i, j) = v;
		}

	}

}

void HSVPrint() 
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat H;
		Mat S;
		Mat V;

		HSV(src, H, S, V);

		imshow("Input image", src);
		imshow("H", H);
		imshow("S", S);
		imshow("V", V);
		waitKey();
	}
}

Mat createMask(Mat src)
{
	int height = src.rows;
	int width = src.cols;
	Mat mask = Mat(height, width, CV_8UC1, Vec3b(255, 255, 255));

	Mat H;
	Mat S;
	Mat V;

	std::vector<Rect> eyes = detectEyes(src);
	HSV(src, H, S, V);

	for (size_t i = 0; i < eyes.size(); i++)
	{
		Rect eye = eyes[i];

		for (int i = eye.y; i < eye.y + eye.height; i++)
		{
			for (int j = eye.x; j < eye.x + eye.width; j++)
			{
				uchar h = H.at<uchar>(i, j);
				uchar s = S.at<uchar>(i, j);
				uchar v = V.at<uchar>(i, j);
				
				float hNotScaled = h * 360.0f / 255.0f;
				float sNotScaled = s / 255.0f;
				float vNotScaled = v / 255.0f;

				if (((hNotScaled >= 0 && hNotScaled <= 10) || (hNotScaled >= 350 && hNotScaled < 360)) && sNotScaled >= 0.4f && vNotScaled >= 0.4f) {
					//is red
					mask.at<uchar>(i, j) = 0;
				}
			}
		}
	}

	return mask;
}

void createMaskPrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat mask = createMask(src);

		imshow("Input image", src);
		imshow("Red eyes mask", mask);
		waitKey();
	}
}

bool isInside(Mat img, int i, int j) 
{
	return (i >= 0 && i < img.rows && j >= 0 && j < img.cols);
}

Mat dilation(Mat src) 
{
	int height = src.rows;
	int width = src.cols;

	Mat copy = src.clone();
	Mat dst = Mat(height, width, CV_8UC1, Vec3b(255, 255, 255));

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			if (copy.at<uchar>(i, j) == 0) {
				dst.at<uchar>(i, j) = 0;
				for (int k = 0; k < 8; k++) {
					int ni = i + dy[k];
					int nj = j + dx[k];
					if (isInside(copy, ni, nj)) dst.at<uchar>(ni, nj) = 0;
				}
			}
		}
	}

	return dst;
}

void dilationPrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat mask = createMask(src);
		Mat dilatedMask = dilation(mask);

		imshow("Input image", src);
		imshow("Red eyes mask", mask);
		imshow("Dilated mask", dilatedMask);
		waitKey();
	}
}

Mat erosion(Mat src) 
{
	int height = src.rows;
	int width = src.cols;

	Mat copy = src.clone();
	Mat dst = Mat(height, width, CV_8UC1, Vec3b(255, 255, 255));

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			if (copy.at<uchar>(i, j) == 0) {
				bool keepPixel = true;
				for (int k = 0; k < 8; k++) {
					int ni = i + dy[k];
					int nj = j + dx[k];
					if (isInside(copy, ni, nj) && copy.at<uchar>(ni, nj) == 255) keepPixel = false;
				}

				if (keepPixel == true) dst.at<uchar>(i, j) = 0;
			}
		}
	}
	return dst;
}

Mat opening(Mat src) 
{
	Mat copy = src.clone();
	Mat dstErosion = erosion(copy);
	Mat dstOpening = dilation(dstErosion);

	return dstOpening;
}

Mat closing(Mat src) 
{
	Mat copy = src.clone();
	Mat dstDilation = dilation(copy);
	Mat dstClosing = erosion(dstDilation);

	return dstClosing;
}

Mat eliminateNoise(Mat src)
{
	Mat noNoise = opening(src);
	Mat noNoiseDilat = dilation(noNoise); //in order to make the exterior contour complete
	return noNoiseDilat;
}

void eliminateNoisePrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat mask = createMask(src);
		Mat noNoise = eliminateNoise(mask);

		imshow("Input image", src);
		imshow("Red eyes mask", mask);
		imshow("Eliminate noise", noNoise);
		waitKey();
	}
}

bool equals(ContourPoint p1, ContourPoint p2) {
	return p1.i == p2.i && p1.j == p2.j;
}

void visitObject(Mat src, int i, int j, Mat& visited)
{
	std::queue<std::pair<int, int>> Q;
	Q.push({ i, j });
	visited.at<uchar>(i, j) = 1;

	while (!Q.empty())
	{
		std::pair<int, int> p = Q.front();
		Q.pop();

		for (int d = 0; d < 8; d++) {
			int ni = p.first + dy[d];
			int nj = p.second + dx[d];
			if (isInside(src, ni, nj) && src.at<uchar>(ni, nj) == 0 && visited.at<uchar>(ni, nj) == 0)
			{
				visited.at<uchar>(ni, nj) = 1;
				Q.push({ ni, nj });
			}
		}
	}
}

Mat exteriorBorder(Mat src)
{
	int height = src.rows;
	int width = src.cols;
	Mat dst = Mat(height, width, CV_8UC1, Scalar(255));
	Mat visited = Mat::zeros(height, width, CV_8UC1);

	for (int i = 0; i < height; i++) 
	{
		for (int j = 0; j < width; j++) 
		{
			uchar pixel = src.at<uchar>(i, j);
			if (pixel == 0 && visited.at<uchar>(i, j) == 0)
			{
				std::vector<ContourPoint> contour;
				int dir = 7;
				ContourPoint p0, p1, pnew, pold;
	
				p0.i = i;
				p0.j = j;
				pnew = p0;
				contour.push_back(p0);

				do {
					if (dir % 2 == 0) {
						dir = (dir + 7) % 8;
					}
					else {
						dir = (dir + 6) % 8;
					}
					bool found = false;

					for (int i = 0; i < 8; i++) {
						int newDir = (dir + i) % 8;
						int ni = pnew.i + dy[newDir];
						int nj = pnew.j + dx[newDir];


						if (isInside(src, ni, nj) && src.at<uchar>(ni, nj) == 0) {
							pold = pnew;
							pnew.i = ni;
							pnew.j = nj;
							contour.push_back(pnew);
							dir = newDir;
							found = true;
							break;
						}
					}
					if (!found)
						break;
					p1 = contour[1];
				} while (!(equals(pnew, p1) && equals(p0, pold) && contour.size() > 2));

				visitObject(src, contour[0].i, contour[0].j, visited);
				for (size_t p = 0; p < contour.size(); p++) {
					dst.at<uchar>(contour[p].i, contour[p].j) = 0;
				}
			}
		}
	}
		
	return dst;
}

void exteriorBorderPrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat mask = createMask(src);
		Mat noNoise = eliminateNoise(mask);
		Mat extBorder = exteriorBorder(noNoise);

		imshow("Input image", src);
		imshow("Red eyes mask", mask);
		imshow("Exterior border", extBorder);
		waitKey();
	}
}

Mat interiorBorder(Mat src)
{
	int height = src.rows;
	int width = src.cols;

	Mat dst = Mat(height, width, CV_8UC1, Scalar(255));
	Mat extBorder = exteriorBorder(src);
	extBorder = dilation(extBorder);

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			uchar reading = src.at<uchar>(i, j);

			if (reading == 0 && extBorder.at<uchar>(i, j) == 255) {
				//then maybe it's an interior border
				//now we need to check
				bool isIntBord = false;
				for (int d = 0; d < 8 && isIntBord == false; d++) {
					int ni = i + dy[d];
					int nj = j + dx[d];
					if (isInside(src, ni, nj) && src.at<uchar>(ni, nj) == 255)
					{
						isIntBord = true;
					}
				}

				if (isIntBord == true)
				{
					dst.at<uchar>(i, j) = 0;
				}
			}
		}
	}
	return dst;
}

void interiorBorderPrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat mask = createMask(src);
		Mat noNoise = eliminateNoise(mask);
		Mat intBorder = interiorBorder(noNoise);

		imshow("Input image", src);
		imshow("Red eyes mask", mask);
		imshow("Interior border", intBorder);
		waitKey();
	}
}

bool equalMatrices(Mat m1, Mat m2) 
{
	int height = m1.rows;
	int width = m1.cols;

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			if (m1.at<uchar>(i, j) != m2.at<uchar>(i, j)) return false;
		}
	}
	return true;
}

Mat interiorBorderFill(Mat src) 
{
	int height = src.rows;
	int width = src.cols;

	Mat complement = Mat(height, width, CV_8UC1);
	Mat interiorExterior = Mat(height, width, CV_8UC1, Scalar(255));
	Mat visited = Mat::zeros(height, width, CV_8UC1);

	int di[4] = { 1, 0, -1, 0 };
	int dj[4] = { 0, -1, 0, 1 };

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			uchar val = src.at<uchar>(i, j);
			uchar neg = 255 - val;
			complement.at<uchar>(i, j) = neg;
		}
	}

	for (int i = 1; i < height; i++)
	{
		for (int j = 1; j < width; j++)
		{
			if (src.at<uchar>(i, j) == 255 && src.at<uchar>(i - 1, j) == 0 && src.at<uchar>(i, j - 1) == 0 && visited.at<uchar>(i - 1, j) == 0  && visited.at<uchar>(i, j - 1) == 0) {

				Mat Xk = Mat(height, width, CV_8UC1, Scalar(255));
				Mat Xkprev = Mat(height, width, CV_8UC1, Scalar(255));

				Xk.at<uchar>(i, j) = 0;

				do {
					Xkprev = Xk.clone();
					for (int ii = 0; ii < height; ii++)
					{
						for (int jj = 0; jj < width; jj++)
						{
							if (Xkprev.at<uchar>(ii, jj) == 0) {
								Xk.at<uchar>(ii, jj) = 0;
								for (int k = 0; k < 4; k++) {
									int ni = ii + di[k];
									int nj = jj + dj[k];
									if (isInside(Xkprev, ni, nj) && complement.at<uchar>(ni, nj) == 0) Xk.at<uchar>(ni, nj) = 0;
								}
							}
						}
					}
				} while (!equalMatrices(Xk, Xkprev));

				for (int ii = 0; ii < height; ii++)
				{
					for (int jj = 0; jj < width; jj++)
					{
						if (src.at<uchar>(ii, jj) == 0 || Xk.at<uchar>(ii, jj) == 0) {
							interiorExterior.at<uchar>(ii, jj) = 0;
						}
					}
				}
				visitObject(interiorExterior, i, j, visited);
			}
		}
	}

	return interiorExterior;
}

void interiorBorderFillPrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat mask = createMask(src);
		Mat noNoise = eliminateNoise(mask);
		Mat intBorder = interiorBorder(noNoise);
		Mat intBorderFilled = interiorBorderFill(intBorder);

		imshow("Input image", src);
		imshow("Red eyes mask", mask);
		imshow("Interior border", intBorder);
		imshow("Interior border filled", intBorderFilled);
		waitKey();
	}
}

Mat fillHoles(Mat src)
{
	Mat noNoise = eliminateNoise(src);
	Mat intBorder = interiorBorder(noNoise);
	Mat intBorderFilled = interiorBorderFill(intBorder);
	Mat noHoles = noNoise.clone();

	int height = src.rows;
	int width = src.cols;

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			if (src.at<uchar>(i, j) == 255 && intBorderFilled.at<uchar>(i, j) == 0)
			{
				noHoles.at<uchar>(i, j) = 0;
			}
		}
	}

	Mat noHolesSmooth = closing(noHoles);

	return noHolesSmooth;
}

void fillHolesPrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat mask = createMask(src);
		Mat noHoles = fillHoles(mask);

		imshow("Input image", src);
		imshow("Red eyes mask", mask);
		imshow("Fill Holes", noHoles);
		waitKey();
	}
}

Mat editMask(Mat src)
{
	Mat noHoles = fillHoles(src);
	Mat dilated = dilation(noHoles);
	return dilated;
}

void editMaskPrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat mask = createMask(src);
		Mat edited = editMask(mask);

		imshow("Input image", src);
		imshow("Red eyes mask", mask);
		imshow("Edited mask", edited);
		waitKey();
	}
}

Mat repairEyes(Mat src)
{
	Mat mask = createMask(src);
	Mat editedMask = editMask(mask);
	Mat repairedImage = src.clone();

	int height = src.rows;
	int width = src.cols;

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			if (editedMask.at<uchar>(i, j) == 0)
			{
				Vec3b reading = src.at<Vec3b>(i, j);
				uchar blueValue = reading[0];
				uchar greenValue = reading[1];
				uchar redValue = reading[2];

				uchar mean = (blueValue + greenValue) / 2;
				redValue = mean;

				repairedImage.at<Vec3b>(i, j) = Vec3b(blueValue, greenValue, redValue);
			}
		}
	}
	return repairedImage;
}

void repairEyesPrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat eyesRepaired = repairEyes(src);

		imshow("Input image", src);
		imshow("Eyes repaired", eyesRepaired);
		waitKey();
	}
}

Mat repairEyesNoPurple(Mat src)
{
	Mat mask = createMask(src);
	Mat editedMask = editMask(mask);
	Mat repairedImage = src.clone();

	int height = src.rows;
	int width = src.cols;

	for (int i = 0; i < height; i++)
	{
		for (int j = 0; j < width; j++)
		{
			if (editedMask.at<uchar>(i, j) == 0)
			{
				Vec3b reading = src.at<Vec3b>(i, j);
				uchar blueValue = reading[0];
				uchar greenValue = reading[1];
				uchar redValue = reading[2];

				uchar mean = (blueValue + greenValue) / 2;
				blueValue = mean;
				greenValue = mean;
				redValue = mean;

				repairedImage.at<Vec3b>(i, j) = Vec3b(blueValue, greenValue, redValue);
			}
		}
	}
	return repairedImage;
}

void repairEyesNoPurplePrint()
{
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{
		Mat src;
		src = imread(fname);

		Mat eyesRepaired = repairEyesNoPurple(src);

		imshow("Input image", src);
		imshow("Eyes repaired", eyesRepaired);
		waitKey();
	}
}

void allStepsPrint() {
	char fname[MAX_PATH];
	while (openFileDlg(fname))
	{

		destroyAllWindows();

		Mat srcColor = imread(fname);

		imshow("Input image", srcColor);
		waitKey();

		//Hystogram Equalization

		Mat srcGray = imread(fname, IMREAD_GRAYSCALE);

		destroyAllWindows();
		imshow("Input image (grayscale)", srcGray);
		waitKey();

		int height = srcGray.rows;
		int width = srcGray.cols;
		Mat output = Mat(height, width, CV_8UC1);

		int* h;
		h = (int*)calloc(256, sizeof(int));

		for (int i = 0; i < height; i++)
		{
			for (int j = 0; j < width; j++)
			{
				uchar reading = srcGray.at<uchar>(i, j);
				h[reading]++;
			}
		}

		showHistogram("Initial histogram", h, 256, 200);
		waitKey();

		output = histogramEqualization(srcGray);

		imshow("After equalization", output);
		waitKey();

		int* histEq;
		histEq = (int*)calloc(256, sizeof(int));

		for (int i = 0; i < height; i++)
		{
			for (int j = 0; j < width; j++)
			{
				uchar reading = output.at<uchar>(i, j);
				histEq[reading]++;
			}
		}

		showHistogram("Equalized histogram", histEq, 256, 200);
		waitKey();

		//Detect Eyes

		Mat detection = srcColor.clone();

		std::vector<Rect> eyes = detectEyes(srcColor);

		for (size_t i = 0; i < eyes.size(); i++)
		{
			Point center(eyes[i].x + eyes[i].width * 0.5, eyes[i].y + eyes[i].height * 0.5);
			int radius = cvRound((eyes[i].width + eyes[i].height) * 0.25);
			circle(detection, center, radius, Scalar(255, 0, 0), 4, 8, 0);
		}

		destroyAllWindows();
		imshow("Eyes detection", detection);
		waitKey();

		//HSV Channels

		Mat H;
		Mat S;
		Mat V;

		HSV(srcColor, H, S, V);

		destroyAllWindows();
		imshow("H Channel", H);
		waitKey();
		imshow("S Channel", S);
		waitKey();
		imshow("V Channel", V);
		waitKey();

		//Create Mask for Red Eyes

		Mat mask = createMask(srcColor);

		destroyAllWindows();
		imshow("Red eyes mask", mask);
		waitKey();

		//Dilate the Mask

		Mat dilatedMask = dilation(mask);

		imshow("Dilated mask", dilatedMask);
		waitKey();

		//Eliminate Noise from Mask

		Mat noNoise = eliminateNoise(mask);

		imshow("Eliminate noise", noNoise);
		waitKey();

		//Print Exterior Border

		Mat extBorder = exteriorBorder(noNoise);

		imshow("Exterior border", extBorder);
		waitKey();

		//Print Interior Border

		Mat intBorder = interiorBorder(noNoise);

		imshow("Interior border", intBorder);
		waitKey();

		//Fill Interior Border

		Mat intBorderFilled = interiorBorderFill(intBorder);
		
		imshow("Interior border filled", intBorderFilled);
		waitKey();

		//Fill Holes from Mask

		Mat noHoles = fillHoles(mask);

		imshow("Fill Holes", noHoles);
		waitKey();

		//Edit the Mask

		Mat edited = editMask(mask);

		imshow("Edited mask", edited);
		waitKey();

		//Repair Eyes

		destroyAllWindows();
		Mat eyesRepaired = repairEyes(srcColor);

		imshow("Eyes repaired", eyesRepaired);
		waitKey();

		//Repair Eyes and Remove Purple Dot

		Mat eyesRepairedNoPurple = repairEyesNoPurple(srcColor);

		imshow("Eyes repaired, no purple dot", eyesRepairedNoPurple);
		waitKey();
	}
}

int main() 
{
	cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_FATAL);
	projectPath = _wgetcwd(0, 0);

	int op;
	do
	{
		system("cls");
		destroyAllWindows();
		printf("Menu:\n");
		printf(" 1 - Perform only histogram equalization\n");
		printf(" 2 - Detect eyes in an image\n");
		printf(" 3 - See only the HSV channels\n");
		printf(" 4 - Create a mask for the red eyes\n");
		printf(" 5 - Dilate the mask\n");
		printf(" 6 - Eliminate noise from mask (Opening)\n");
		printf(" 7 - Print exterior border of the mask\n");
		printf(" 8 - Print interior border of the mask\n");
		printf(" 9 - Fill interior border of the mask\n");
		printf(" 10 - Fill holes from mask\n");
		printf(" 11 - Customize/Edit the mask (eliminate noise, fill holes, dilate)\n");
		printf(" 12 - Repair eyes color from red to normal color\n");
		printf(" 13 - Repair eyes color and remove the purple dot\n");
		printf(" 14 - Print all steps from the beginning to the end\n");
		printf(" 0 - Exit\n\n");
		printf("Option: ");
		scanf("%d", &op);
		switch (op)
		{
			case 1:
				histogramEqualizationPrint();
				break;
			case 2:
				detectEyesPrint();
				break;
			case 3:
				HSVPrint();
				break;
			case 4:
				createMaskPrint();
				break;
			case 5:
				dilationPrint();
				break;
			case 6:
				eliminateNoisePrint();
				break;
			case 7:
				exteriorBorderPrint();
				break;
			case 8:
				interiorBorderPrint();
				break;
			case 9:
				interiorBorderFillPrint();
				break;
			case 10:
				fillHolesPrint();
				break;
			case 11:
				editMaskPrint();
				break;
			case 12:
				repairEyesPrint();
				break;
			case 13:
				repairEyesNoPurplePrint();
				break;
			case 14:
				allStepsPrint();
				break;
		}
	} while (op != 0);
	return 0;
		
	return 0;
}