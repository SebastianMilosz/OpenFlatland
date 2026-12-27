#include "zone_shape.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
ZoneShape::ZoneShape( const std::string& name, const int level, const std::string& corners ) :
    Object( name, nullptr ),
    Level  ( this, "Level"  , level  , cPropertyInfo().Kind( KIND_NUMBER ).Description("Difficulty: 0 safe, every level higher has richer food and more and stronger hazards") ),
    Corners( this, "Corners", corners, cPropertyInfo().Kind( KIND_TEXT   ).Description("Corner points x;y separated by spaces. Edit mode: drag a corner, Ctrl+click an edge adds one, Delete removes the selected one") ),
    Hazards( this, "Hazards", 1.0F   , cPropertyInfo().Kind( KIND_REAL   ).Description("Hazard coverage of the level multiplied by this, 0 = no hazards in this shape (a puzzle is the danger there)") ),
    Plants ( this, "Plants" , 0      , cPropertyInfo().Kind( KIND_NUMBER ).Description("Plants the flora keeps alive in this shape at least: food on the way further, 0 = none") )
{
}

/*****************************************************************************/
/**
  * @brief Pairs "x;y" separated by spaces, a broken pair is skipped
 **
******************************************************************************/
const std::vector<sf::Vector2f>& ZoneShape::GetCorners() const
{
    const std::string& text = Corners.GetConstValue();

    if (text != m_parsedText)
    {
        m_parsedText = text;
        m_corners.clear();

        std::istringstream stream( text );
        std::string        pair;

        while (stream >> pair)
        {
            const std::size_t separator = pair.find( ';' );

            if (separator == std::string::npos)
            {
                continue;
            }

            try
            {
                m_corners.emplace_back( std::stof( pair.substr( 0U, separator ) ), std::stof( pair.substr( separator + 1U ) ) );
            }
            catch (...)
            {
                // Not a number, the pair is ignored
            }
        }
    }

    return m_corners;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
std::string ZoneShape::ToText( const std::vector<sf::Vector2f>& corners )
{
    std::string text;

    for (const sf::Vector2f& corner : corners)
    {
        text += (text.empty() ? "" : " ") + std::to_string( (int)std::lround( corner.x ) ) + ";" + std::to_string( (int)std::lround( corner.y ) );
    }
    return text;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void ZoneShape::SetCorners( const std::vector<sf::Vector2f>& corners )
{
    Corners = ToText( corners );
}

/*****************************************************************************/
/**
  * @brief Even-odd rule, works for concave shapes
 **
******************************************************************************/
bool ZoneShape::Contains( const float x, const float y ) const
{
    const std::vector<sf::Vector2f>& corners = GetCorners();

    if (corners.size() < 3U)
    {
        return false;
    }

    bool inside = false;

    for (size_t i = 0U, j = corners.size() - 1U; i < corners.size(); j = i++)
    {
        const sf::Vector2f& a = corners[i];
        const sf::Vector2f& b = corners[j];

        if (((a.y > y) != (b.y > y)) && (x < (b.x - a.x) * (y - a.y) / (b.y - a.y) + a.x))
        {
            inside = !inside;
        }
    }
    return inside;
}

/*****************************************************************************/
/**
  * @brief Shoelace formula
 **
******************************************************************************/
float ZoneShape::Area() const
{
    const std::vector<sf::Vector2f>& corners = GetCorners();
    float                            twice   = 0.0F;

    for (size_t i = 0U, j = corners.size() - 1U; i < corners.size(); j = i++)
    {
        twice += corners[j].x * corners[i].y - corners[i].x * corners[j].y;
    }
    return std::fabs( twice ) * 0.5F;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
sf::FloatRect ZoneShape::Bounds() const
{
    const std::vector<sf::Vector2f>& corners = GetCorners();

    if (corners.empty())
    {
        return sf::FloatRect();
    }

    sf::Vector2f low  = corners[0];
    sf::Vector2f high = corners[0];

    for (const sf::Vector2f& corner : corners)
    {
        low.x  = std::min( low.x , corner.x );
        low.y  = std::min( low.y , corner.y );
        high.x = std::max( high.x, corner.x );
        high.y = std::max( high.y, corner.y );
    }
    return sf::FloatRect( low, high - low );
}
