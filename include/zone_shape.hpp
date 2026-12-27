#ifndef ZONE_SHAPE_HPP_INCLUDED
#define ZONE_SHAPE_HPP_INCLUDED

#include <serializable_object.hpp>
#include <extpoint2d.hpp>

#include <SFML/Graphics/Rect.hpp>
#include <SFML/System/Vector2.hpp>

#include <string>
#include <vector>

/*****************************************************************************/
/**
  * @brief Closed area of one difficulty level, corners edited with the mouse.
  *        Where areas overlap the higher level counts, outside all is level 0
 **
******************************************************************************/
class ZoneShape : public codeframe::Object
{
        CODEFRAME_META_CLASS_NAME( "ZoneShape" );
        CODEFRAME_META_BUILD_TYPE( codeframe::DYNAMIC );

    public:
                 ZoneShape( const std::string& name, const int level, const std::string& corners );
        virtual ~ZoneShape() = default;

        codeframe::Property<int        > Level;
        codeframe::Property<std::string> Corners;   ///< "x;y x;y ...", at least 3
        codeframe::Property<float      > Hazards;   ///< Hazard coverage of the level multiplied by this, 0 = none
        codeframe::Property<int        > Plants;    ///< Plants the flora keeps alive in this shape at least

        // Corners as points, read again when the text changed
        const std::vector<sf::Vector2f>& GetCorners() const;
        void                             SetCorners( const std::vector<sf::Vector2f>& corners );

        bool          IsValid() const { return GetCorners().size() >= 3U; }
        bool          Contains( const float x, const float y ) const;
        float         Area() const;
        sf::FloatRect Bounds() const;

        static std::string ToText( const std::vector<sf::Vector2f>& corners );

    private:
        mutable std::string               m_parsedText;
        mutable std::vector<sf::Vector2f> m_corners;
};

#endif // ZONE_SHAPE_HPP_INCLUDED
